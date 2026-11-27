import 'dart:math' as math;
import 'dart:typed_data';

/// MobileFaceNet output size.
const int kEmbeddingSize = 192;

/// Maximum number of registered people.
const int kMaxFaces = 1000;

/// Returns a new L2-normalised copy of [v].
Float32List l2Normalize(Float32List v) {
  double sum = 0;
  for (int i = 0; i < v.length; i++) {
    sum += v[i] * v[i];
  }
  final norm = math.sqrt(sum);
  final out = Float32List(v.length);
  if (norm < 1e-10) return out;
  for (int i = 0; i < v.length; i++) {
    out[i] = v[i] / norm;
  }
  return out;
}

/// Dot product. For L2-normalised vectors this is the cosine similarity.
double dot(Float32List a, Float32List b) {
  double s = 0;
  for (int i = 0; i < a.length; i++) {
    s += a[i] * b[i];
  }
  return s;
}

/// Normalised mean of several (normalised) embeddings.
Float32List averageEmbeddings(List<Float32List> list) {
  if (list.isEmpty) throw ArgumentError('empty list');
  final acc = Float32List(list.first.length);
  for (final e in list) {
    for (int i = 0; i < acc.length; i++) {
      acc[i] += e[i];
    }
  }
  return l2Normalize(acc);
}

class FaceMatch {
  const FaceMatch(this.personId, this.name, this.similarity);
  final int personId;
  final String name;

  /// Cosine similarity in [-1, 1].
  final double similarity;

  @override
  String toString() => 'FaceMatch($personId, $name, ${similarity.toStringAsFixed(3)})';
}

/// Embedding slot of a person: the locked original registration, or the
/// rolling "latest" sample refreshed from confident live recognitions.
const int kSlotOriginal = 0;
const int kSlotLatest = 1;

/// Best match plus the best score of any *other* person (for margin checks).
class MatchResult {
  const MatchResult(this.best, this.runnerUpSimilarity);
  final FaceMatch best;

  /// Highest similarity among other people, or -1 if there is none.
  final double runnerUpSimilarity;
  double get margin => best.similarity - runnerUpSimilarity;
}

/// In-memory brute-force index stored as one contiguous matrix.
///
/// Each person has up to 2 rows (original + latest), so 1000 people = at most
/// 2000 x 192 floats (1.5 MB). A full search is ~384k multiply-adds, about
/// 1 ms on a phone, so no approximate index is needed.
class FaceIndex {
  FaceIndex({this.dim = kEmbeddingSize, this.capacity = kMaxFaces * 2})
      : _data = Float32List(dim * capacity);

  final int dim;

  /// Maximum number of rows (embeddings), not people.
  final int capacity;
  final Float32List _data;
  final List<int> _ids = <int>[];
  final List<int> _slots = <int>[];
  final List<String> _names = <String>[];

  /// Number of rows (embeddings).
  int get length => _ids.length;

  /// Number of distinct people.
  int get personCount => _ids.toSet().length;
  bool get isFull => _ids.length >= capacity;

  void clear() {
    _ids.clear();
    _slots.clear();
    _names.clear();
  }

  int _row(int id, int slot) {
    for (int r = 0; r < _ids.length; r++) {
      if (_ids[r] == id && _slots[r] == slot) return r;
    }
    return -1;
  }

  bool has(int id, {int slot = kSlotOriginal}) => _row(id, slot) >= 0;

  /// Adds a person's embedding in [slot]; throws if that slot already exists.
  void add(int id, String name, Float32List embedding, {int slot = kSlotOriginal}) {
    if (_row(id, slot) >= 0) throw StateError('id $id slot $slot already indexed');
    _insert(id, name, embedding, slot);
  }

  /// Adds or replaces the embedding in [slot].
  void upsert(int id, String name, Float32List embedding, {int slot = kSlotLatest}) {
    final r = _row(id, slot);
    if (r < 0) {
      _insert(id, name, embedding, slot);
    } else {
      _checkDim(embedding);
      _data.setRange(r * dim, r * dim + dim, l2Normalize(embedding));
      _names[r] = name;
    }
  }

  void _checkDim(Float32List e) {
    if (e.length != dim) throw ArgumentError('embedding must have $dim values');
  }

  void _insert(int id, String name, Float32List embedding, int slot) {
    _checkDim(embedding);
    if (isFull) throw StateError('Face index full ($capacity rows)');
    final n = l2Normalize(embedding);
    _data.setRange(length * dim, length * dim + dim, n);
    _ids.add(id);
    _slots.add(slot);
    _names.add(name);
  }

  void _removeRow(int idx) {
    final last = length - 1;
    if (idx != last) {
      // Swap-remove keeps the matrix dense.
      _data.setRange(idx * dim, idx * dim + dim, _data, last * dim);
      _ids[idx] = _ids[last];
      _slots[idx] = _slots[last];
      _names[idx] = _names[last];
    }
    _ids.removeLast();
    _slots.removeLast();
    _names.removeLast();
  }

  /// Removes every row of person [id].
  bool remove(int id) {
    bool any = false;
    for (int r = _ids.length - 1; r >= 0; r--) {
      if (_ids[r] == id) {
        _removeRow(r);
        any = true;
      }
    }
    return any;
  }

  /// Removes only one slot of person [id] (e.g. reset the "latest" sample).
  bool removeSlot(int id, int slot) {
    final r = _row(id, slot);
    if (r < 0) return false;
    _removeRow(r);
    return true;
  }

  void rename(int id, String name) {
    for (int r = 0; r < _ids.length; r++) {
      if (_ids[r] == id) _names[r] = name;
    }
  }

  /// Similarity between [query] and the stored embedding in [slot], or null.
  double? similarityTo(int id, Float32List query, {int slot = kSlotLatest}) {
    final r = _row(id, slot);
    if (r < 0) return null;
    double s = 0;
    for (int i = 0; i < dim; i++) {
      s += _data[r * dim + i] * query[i];
    }
    return s;
  }

  /// Best person (max over their original/latest rows) and the runner-up
  /// score of a different person.
  MatchResult? search(Float32List query) {
    if (_ids.isEmpty) return null;
    final bestPerPerson = <int, double>{};
    final bestRow = <int, int>{};
    final d = _data;
    for (int r = 0; r < _ids.length; r++) {
      final base = r * dim;
      double s = 0;
      for (int i = 0; i < dim; i++) {
        s += d[base + i] * query[i];
      }
      final id = _ids[r];
      final prev = bestPerPerson[id];
      if (prev == null || s > prev) {
        bestPerPerson[id] = s;
        bestRow[id] = r;
      }
    }
    int bestId = -1;
    double bestSim = -2, second = -1;
    bestPerPerson.forEach((id, s) {
      if (s > bestSim) {
        if (bestId != -1) second = math.max(second, bestSim);
        bestSim = s;
        bestId = id;
      } else if (s > second) {
        second = s;
      }
    });
    final r = bestRow[bestId]!;
    return MatchResult(FaceMatch(bestId, _names[r], bestSim), second);
  }

  /// Best match for a normalised [query], or null if the index is empty.
  FaceMatch? best(Float32List query) => search(query)?.best;
}
