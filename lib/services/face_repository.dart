import 'dart:typed_data';

import 'package:path/path.dart' as p;
import 'package:sqflite/sqflite.dart';

import '../core/face_index.dart';
import '../core/settings.dart';

class Person {
  const Person({required this.id, required this.name, required this.createdAt, this.latestUpdatedAt});
  final int id;
  final String name;
  final int createdAt;

  /// When the rolling "latest" sample was last refreshed (null = original only).
  final int? latestUpdatedAt;

  Person copyWith({String? name, int? latestUpdatedAt, bool clearLatest = false}) => Person(
        id: id,
        name: name ?? this.name,
        createdAt: createdAt,
        latestUpdatedAt: clearLatest ? null : (latestUpdatedAt ?? this.latestUpdatedAt),
      );
}

/// SQLite persistence + the in-memory [FaceIndex] used for matching.
class FaceRepository {
  late Database _db;
  final FaceIndex index = FaceIndex();
  final Map<int, Person> _people = {};

  List<Person> get people =>
      _people.values.toList()..sort((a, b) => a.name.toLowerCase().compareTo(b.name.toLowerCase()));
  int get count => _people.length;
  bool get isFull => _people.length >= kMaxFaces;

  Future<void> open() async {
    final dir = await getDatabasesPath();
    _db = await openDatabase(
      p.join(dir, 'face_guard.db'),
      version: 2,
      onCreate: (db, _) async {
        await db.execute('CREATE TABLE persons('
            'id INTEGER PRIMARY KEY AUTOINCREMENT, '
            'name TEXT NOT NULL, '
            'created_at INTEGER NOT NULL, '
            'embedding BLOB NOT NULL, '
            'thumb BLOB, '
            'latest_embedding BLOB, '
            'latest_updated_at INTEGER)');
        await db.execute('CREATE TABLE settings(k TEXT PRIMARY KEY, v TEXT)');
      },
      onUpgrade: (db, oldVersion, _) async {
        // v1 -> v2: rolling "latest" sample per person. Existing data is kept.
        if (oldVersion < 2) {
          await db.execute('ALTER TABLE persons ADD COLUMN latest_embedding BLOB');
          await db.execute('ALTER TABLE persons ADD COLUMN latest_updated_at INTEGER');
        }
      },
    );
    final rows = await _db.query('persons',
        columns: ['id', 'name', 'created_at', 'embedding', 'latest_embedding', 'latest_updated_at']);
    index.clear();
    _people.clear();
    for (final r in rows) {
      final emb = _blobToEmbedding(r['embedding'] as Uint8List);
      if (emb.length != kEmbeddingSize || _people.length >= kMaxFaces) continue;
      final latestBlob = r['latest_embedding'] as Uint8List?;
      final latest = latestBlob == null ? null : _blobToEmbedding(latestBlob);
      final hasLatest = latest != null && latest.length == kEmbeddingSize;
      final person = Person(
        id: r['id'] as int,
        name: r['name'] as String,
        createdAt: r['created_at'] as int,
        latestUpdatedAt: hasLatest ? r['latest_updated_at'] as int? : null,
      );
      _people[person.id] = person;
      index.add(person.id, person.name, emb);
      if (hasLatest) index.upsert(person.id, person.name, latest, slot: kSlotLatest);
    }
  }

  Future<Person> add(String name, Float32List embedding, Uint8List? thumbBmp) async {
    if (isFull) throw StateError('Face limit of $kMaxFaces reached');
    final now = DateTime.now().millisecondsSinceEpoch;
    final id = await _db.insert('persons', {
      'name': name,
      'created_at': now,
      'embedding': _embeddingToBlob(embedding),
      'thumb': thumbBmp,
    });
    final person = Person(id: id, name: name, createdAt: now);
    _people[id] = person;
    index.add(id, name, embedding);
    return person;
  }

  Future<void> delete(int id) async {
    await _db.delete('persons', where: 'id = ?', whereArgs: [id]);
    _people.remove(id);
    index.remove(id);
  }

  Future<void> rename(int id, String name) async {
    await _db.update('persons', {'name': name}, where: 'id = ?', whereArgs: [id]);
    final old = _people[id];
    if (old != null) _people[id] = old.copyWith(name: name);
    index.rename(id, name);
  }

  Person? person(int id) => _people[id];

  /// Replaces the rolling "latest" sample (the original is never touched).
  Future<void> updateLatest(int id, Float32List embedding) async {
    final p = _people[id];
    if (p == null) return;
    final now = DateTime.now().millisecondsSinceEpoch;
    await _db.update(
      'persons',
      {'latest_embedding': _embeddingToBlob(embedding), 'latest_updated_at': now},
      where: 'id = ?',
      whereArgs: [id],
    );
    if (!_people.containsKey(id)) return; // deleted meanwhile
    _people[id] = p.copyWith(latestUpdatedAt: now);
    index.upsert(id, p.name, embedding, slot: kSlotLatest);
  }

  /// Drops the "latest" sample so only the original registration is used.
  Future<void> resetLatest(int id) async {
    await _db.update('persons', {'latest_embedding': null, 'latest_updated_at': null},
        where: 'id = ?', whereArgs: [id]);
    final p = _people[id];
    if (p != null) _people[id] = p.copyWith(clearLatest: true);
    index.removeSlot(id, kSlotLatest);
  }

  final Map<int, Uint8List?> _thumbCache = {};

  Future<Uint8List?> thumb(int id) async {
    if (_thumbCache.containsKey(id)) return _thumbCache[id];
    final rows = await _db.query('persons', columns: ['thumb'], where: 'id = ?', whereArgs: [id]);
    final t = rows.isEmpty ? null : rows.first['thumb'] as Uint8List?;
    if (_thumbCache.length > 200) _thumbCache.clear();
    _thumbCache[id] = t;
    return t;
  }

  Future<AppSettings> loadSettings() async {
    final rows = await _db.query('settings');
    return AppSettings.fromMap({for (final r in rows) r['k'] as String: r['v'] as String});
  }

  Future<void> saveSettings(AppSettings s) async {
    final batch = _db.batch();
    s.toMap().forEach((k, v) {
      batch.insert('settings', {'k': k, 'v': v}, conflictAlgorithm: ConflictAlgorithm.replace);
    });
    await batch.commit(noResult: true);
  }

  static Uint8List _embeddingToBlob(Float32List e) =>
      Uint8List.fromList(e.buffer.asUint8List(e.offsetInBytes, e.lengthInBytes));

  static Float32List _blobToEmbedding(Uint8List blob) =>
      Uint8List.fromList(blob).buffer.asFloat32List();
}
