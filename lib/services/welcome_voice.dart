import 'package:flutter/foundation.dart';
import 'package:flutter_tts/flutter_tts.dart';

/// Speaks "Welcome, <name>" with a female voice when one is installed.
///
/// Android's TTS API does not report voice gender, so voices are chosen by
/// their Google TTS ids (stable across devices), then by a "female" name,
/// falling back to the default voice with a slightly raised pitch.
class WelcomeVoice {
  WelcomeVoice._();

  static final FlutterTts _tts = FlutterTts();
  static Future<void>? _init;

  /// Known female Google TTS voices, in order of preference (Indian English first).
  static const List<String> _femaleVoiceIds = [
    'en-in-x-ahp',
    'en-in-x-cxx',
    'en-in-x-ena',
    'en-us-x-sfg',
    'en-us-x-tpc',
    'en-us-x-tpf',
    'en-us-x-iob',
    'en-gb-x-gba',
    'en-gb-x-gbc',
    'en-gb-x-gbg',
  ];

  /// Prepares the TTS engine (call early so the first welcome is instant).
  static Future<void> warmUp() => _init ??= _configure();

  static Future<void> _configure() async {
    try {
      await _tts.setLanguage('en-IN');
      await _tts.setSpeechRate(0.5);
      await _tts.setVolume(1.0);
      await _tts.setPitch(1.1);
      final voices = await _tts.getVoices;
      if (voices is! List) return;
      final list = <Map<String, String>>[
        for (final v in voices)
          if (v is Map) {'name': '${v['name']}', 'locale': '${v['locale']}'},
      ];
      Map<String, String>? pick;
      for (final id in _femaleVoiceIds) {
        final hits = list.where((v) => v['name']!.toLowerCase().startsWith(id)).toList();
        if (hits.isEmpty) continue;
        // Prefer the offline ("local") variant: no network delay.
        pick = hits.firstWhere((v) => v['name']!.contains('local'), orElse: () => hits.first);
        break;
      }
      if (pick == null) {
        for (final v in list) {
          if (v['name']!.toLowerCase().contains('female') && v['locale']!.toLowerCase().startsWith('en')) {
            pick = v;
            break;
          }
        }
      }
      if (pick != null) await _tts.setVoice(pick);
    } catch (e) {
      debugPrint('TTS setup failed: $e');
    }
  }

  static Future<void> welcome(String name) async {
    await warmUp();
    try {
      await _tts.stop();
      await _tts.speak('Welcome, $name');
    } catch (e) {
      debugPrint('TTS speak failed: $e');
    }
  }

  static Future<void> stop() async {
    try {
      await _tts.stop();
    } catch (_) {}
  }
}
