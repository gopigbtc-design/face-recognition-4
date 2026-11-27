import 'liveness.dart';

class AppSettings {
  const AppSettings({
    this.matchThreshold = 0.60,
    this.spoofThreshold = 0.20,
    this.recognizeChallenges = 0,
    this.registerChallenges = 0,
    this.adaptiveBlink = true,
    this.minFaceRatio = 0.25,
    this.minSharpness = 80,
    this.antiSpoofEnabled = true,
    this.showStats = true,
    this.lightMode = 2,
    this.autoUpdateSamples = true,
    this.welcomeVoice = true,
  });

  /// Keep a rolling "latest" sample per person from confident live matches.
  final bool autoUpdateSamples;

  /// Speak "Welcome, <name>" after a successful recognition.
  final bool welcomeVoice;

  /// Screen fill light for dark scenes: 0 = off, 1 = always on, 2 = auto.
  final int lightMode;

  /// Cosine similarity needed to accept an identity (0.60 ≈ the reference
  /// MobileFaceNet threshold of squared-L2 distance 0.8).
  final double matchThreshold;
  final double spoofThreshold;
  final int recognizeChallenges;
  final int registerChallenges;

  /// Passive mode: ask for one blink only when the spoof score is borderline.
  final bool adaptiveBlink;

  /// Minimum face width relative to the frame width.
  final double minFaceRatio;

  /// Anti-spoof frames whose crop has fewer strong edges than this are
  /// treated as too blurry to judge and skipped.
  final int minSharpness;
  final bool antiSpoofEnabled;
  final bool showStats;

  LivenessConfig livenessConfig({required bool register}) => LivenessConfig(
        challengeCount: register ? registerChallenges : recognizeChallenges,
        adaptiveBlink: adaptiveBlink,
        passiveEnabled: antiSpoofEnabled,
        spoofThreshold: spoofThreshold,
        minLaplacian: minSharpness,
      );

  AppSettings copyWith({
    double? matchThreshold,
    double? spoofThreshold,
    int? recognizeChallenges,
    int? registerChallenges,
    bool? adaptiveBlink,
    double? minFaceRatio,
    int? minSharpness,
    bool? antiSpoofEnabled,
    bool? showStats,
    int? lightMode,
    bool? autoUpdateSamples,
    bool? welcomeVoice,
  }) =>
      AppSettings(
        matchThreshold: matchThreshold ?? this.matchThreshold,
        spoofThreshold: spoofThreshold ?? this.spoofThreshold,
        recognizeChallenges: recognizeChallenges ?? this.recognizeChallenges,
        registerChallenges: registerChallenges ?? this.registerChallenges,
        adaptiveBlink: adaptiveBlink ?? this.adaptiveBlink,
        minFaceRatio: minFaceRatio ?? this.minFaceRatio,
        minSharpness: minSharpness ?? this.minSharpness,
        antiSpoofEnabled: antiSpoofEnabled ?? this.antiSpoofEnabled,
        showStats: showStats ?? this.showStats,
        lightMode: lightMode ?? this.lightMode,
        autoUpdateSamples: autoUpdateSamples ?? this.autoUpdateSamples,
        welcomeVoice: welcomeVoice ?? this.welcomeVoice,
      );

  Map<String, String> toMap() => {
        'matchThreshold': '$matchThreshold',
        'spoofThreshold': '$spoofThreshold',
        'recognizeChallenges': '$recognizeChallenges',
        'registerChallenges': '$registerChallenges',
        'adaptiveBlink': '$adaptiveBlink',
        'minFaceRatio': '$minFaceRatio',
        'minSharpness': '$minSharpness',
        'antiSpoofEnabled': '$antiSpoofEnabled',
        'showStats': '$showStats',
        'lightMode': '$lightMode',
        'autoUpdateSamples': '$autoUpdateSamples',
        'welcomeVoice': '$welcomeVoice',
      };

  factory AppSettings.fromMap(Map<String, String> m) {
    const d = AppSettings();
    double dbl(String k, double def) => double.tryParse(m[k] ?? '') ?? def;
    int i(String k, int def) => int.tryParse(m[k] ?? '') ?? def;
    bool b(String k, bool def) => m[k] == null ? def : m[k] == 'true';
    return AppSettings(
      matchThreshold: dbl('matchThreshold', d.matchThreshold),
      spoofThreshold: dbl('spoofThreshold', d.spoofThreshold),
      recognizeChallenges: i('recognizeChallenges', d.recognizeChallenges),
      registerChallenges: i('registerChallenges', d.registerChallenges),
      adaptiveBlink: b('adaptiveBlink', d.adaptiveBlink),
      minFaceRatio: dbl('minFaceRatio', d.minFaceRatio),
      minSharpness: i('minSharpness', d.minSharpness),
      antiSpoofEnabled: b('antiSpoofEnabled', d.antiSpoofEnabled),
      showStats: b('showStats', d.showStats),
      lightMode: i('lightMode', d.lightMode),
      autoUpdateSamples: b('autoUpdateSamples', d.autoUpdateSamples),
      welcomeVoice: b('welcomeVoice', d.welcomeVoice),
    );
  }
}
