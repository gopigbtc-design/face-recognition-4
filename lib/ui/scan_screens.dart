import 'dart:async';

import 'package:flutter/material.dart';
import 'package:wakelock_plus/wakelock_plus.dart';

import '../core/face_index.dart';
import '../services/app_services.dart';
import '../services/face_scan_controller.dart';
import '../services/welcome_voice.dart';
import 'face_scan_view.dart';

/// Mixin that owns a [FaceScanController] and releases the camera when the
/// app goes to the background.
mixin _ScanLifecycle<T extends StatefulWidget> on State<T>, WidgetsBindingObserver {
  late final FaceScanController controller;

  ScanMode get scanMode;

  void initScan() {
    controller = FaceScanController(mode: scanMode);
    WidgetsBinding.instance.addObserver(this);
    _keepScreenOn(true);
    controller.init();
  }

  void disposeScan() {
    WidgetsBinding.instance.removeObserver(this);
    _keepScreenOn(false);
    controller.dispose();
  }

  /// Keeps the display awake while a scan screen is open.
  void _keepScreenOn(bool on) {
    (on ? WakelockPlus.enable() : WakelockPlus.disable())
        .catchError((Object e) => debugPrint('Wakelock error: $e'));
  }

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    if (state == AppLifecycleState.inactive || state == AppLifecycleState.paused) {
      controller.pause();
    } else if (state == AppLifecycleState.resumed) {
      _keepScreenOn(true);
      controller.resume();
    }
  }

  Widget switchCameraButton() => AnimatedBuilder(
        animation: controller,
        builder: (_, __) => controller.canSwitchCamera
            ? IconButton(
                tooltip: 'Switch camera',
                icon: const Icon(Icons.cameraswitch),
                onPressed: controller.switchCamera,
              )
            : const SizedBox.shrink(),
      );
}

// ---------------------------------------------------------------------------
// Live recognition
// ---------------------------------------------------------------------------

class RecognitionScreen extends StatefulWidget {
  const RecognitionScreen({super.key});

  @override
  State<RecognitionScreen> createState() => _RecognitionScreenState();
}

class _RecognitionScreenState extends State<RecognitionScreen>
    with WidgetsBindingObserver, _ScanLifecycle<RecognitionScreen> {
  static const Duration welcomeDuration = Duration(seconds: 3);

  bool _welcomed = false;
  Timer? _homeTimer;

  @override
  ScanMode get scanMode => ScanMode.recognize;

  @override
  void initState() {
    super.initState();
    initScan();
    controller.addListener(_onChange);
  }

  @override
  void dispose() {
    _homeTimer?.cancel();
    controller.removeListener(_onChange);
    disposeScan();
    super.dispose();
  }

  void _onChange() {
    final m = controller.match;
    if (_welcomed || !mounted || controller.status != ScanStatus.recognized || m == null) return;
    _welcomed = true;
    controller.hold(); // freeze scanning while the welcome is shown
    WidgetsBinding.instance.addPostFrameCallback((_) => _showWelcome(m));
  }

  Future<void> _showWelcome(FaceMatch m) async {
    if (!mounted) return;
    if (AppServices.settings.value.welcomeVoice) WelcomeVoice.welcome(m.name);
    final nav = Navigator.of(context);
    // Back to the home screen (closes the popup and this screen).
    _homeTimer = Timer(welcomeDuration, () {
      if (mounted) nav.popUntil((route) => route.isFirst);
    });
    await showGeneralDialog<void>(
      context: context,
      barrierDismissible: false,
      barrierLabel: 'Welcome',
      barrierColor: Colors.black54,
      transitionDuration: const Duration(milliseconds: 550),
      pageBuilder: (ctx, _, __) => PopScope(canPop: false, child: _WelcomeCard(match: m)),
      transitionBuilder: (ctx, anim, _, child) => FadeTransition(
        opacity: CurvedAnimation(parent: anim, curve: Curves.easeOut),
        child: ScaleTransition(
          scale: CurvedAnimation(parent: anim, curve: Curves.elasticOut, reverseCurve: Curves.easeIn),
          child: child,
        ),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      backgroundColor: Colors.black,
      appBar: AppBar(
        title: const Text('Live Recognition'),
        actions: [switchCameraButton()],
      ),
      body: FaceScanView(controller: controller),
    );
  }
}

/// Animated "Welcome, <name>" card with the person's photo and a 3 s countdown.
class _WelcomeCard extends StatelessWidget {
  const _WelcomeCard({required this.match});

  final FaceMatch match;

  @override
  Widget build(BuildContext context) {
    const green = Color(0xFF2ECC71);
    final theme = Theme.of(context);
    return Center(
      child: Material(
        color: theme.colorScheme.surface,
        elevation: 12,
        borderRadius: BorderRadius.circular(28),
        child: Container(
          width: 300,
          padding: const EdgeInsets.fromLTRB(24, 28, 24, 20),
          child: Column(
            mainAxisSize: MainAxisSize.min,
            children: [
              Container(
                padding: const EdgeInsets.all(4),
                decoration: const BoxDecoration(color: green, shape: BoxShape.circle),
                child: FutureBuilder(
                  future: AppServices.repo.thumb(match.personId),
                  builder: (context, snap) {
                    final bytes = snap.data;
                    return CircleAvatar(
                      radius: 52,
                      backgroundColor: theme.colorScheme.surfaceContainerHighest,
                      backgroundImage: bytes != null ? MemoryImage(bytes) : null,
                      child: bytes == null ? const Icon(Icons.person, size: 56) : null,
                    );
                  },
                ),
              ),
              const SizedBox(height: 18),
              Text('Welcome', style: theme.textTheme.titleMedium?.copyWith(color: green, letterSpacing: 1.2)),
              const SizedBox(height: 6),
              Text(
                match.name,
                textAlign: TextAlign.center,
                style: theme.textTheme.headlineMedium?.copyWith(fontWeight: FontWeight.bold),
              ),
              const SizedBox(height: 6),
              Text(
                'Verified live  •  ${(match.similarity * 100).toStringAsFixed(0)}% match',
                style: theme.textTheme.bodySmall,
              ),
              const SizedBox(height: 18),
              // Countdown until returning to the home screen.
              TweenAnimationBuilder<double>(
                tween: Tween(begin: 1, end: 0),
                duration: _RecognitionScreenState.welcomeDuration,
                builder: (context, v, _) => ClipRRect(
                  borderRadius: BorderRadius.circular(4),
                  child: LinearProgressIndicator(value: v, minHeight: 5, color: green),
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }
}

// ---------------------------------------------------------------------------
// Registration
// ---------------------------------------------------------------------------

class RegisterScreen extends StatefulWidget {
  const RegisterScreen({super.key, required this.name});

  final String name;

  @override
  State<RegisterScreen> createState() => _RegisterScreenState();
}

class _RegisterScreenState extends State<RegisterScreen>
    with WidgetsBindingObserver, _ScanLifecycle<RegisterScreen> {
  bool _dialogOpen = false;
  bool _saving = false;

  @override
  ScanMode get scanMode => ScanMode.register;

  @override
  void initState() {
    super.initState();
    initScan();
    controller.addListener(_onChange);
  }

  @override
  void dispose() {
    controller.removeListener(_onChange);
    disposeScan();
    super.dispose();
  }

  void _onChange() {
    final cap = controller.capture;
    if (cap != null && !_dialogOpen && mounted) {
      _dialogOpen = true;
      WidgetsBinding.instance.addPostFrameCallback((_) => _confirm(cap));
    }
  }

  Future<void> _confirm(RegistrationCapture cap) async {
    final dup = cap.duplicate;
    final save = await showDialog<bool>(
      context: context,
      barrierDismissible: false,
      builder: (ctx) => AlertDialog(
        title: Text('Register "${widget.name}"?'),
        content: Column(
          mainAxisSize: MainAxisSize.min,
          children: [
            if (cap.thumbBmp != null)
              ClipRRect(
                borderRadius: BorderRadius.circular(12),
                child: Image.memory(cap.thumbBmp!, width: 140, height: 140, fit: BoxFit.cover, gaplessPlayback: true),
              ),
            const SizedBox(height: 12),
            const Text('Liveness verified ✓'),
            if (dup != null) ...[
              const SizedBox(height: 12),
              Text(
                'This face already matches "${dup.name}" '
                '(${(dup.similarity * 100).toStringAsFixed(0)}% similar). '
                'Registering again creates a duplicate.',
                style: const TextStyle(color: Colors.orange),
              ),
            ],
          ],
        ),
        actions: [
          TextButton(onPressed: () => Navigator.pop(ctx, false), child: const Text('Retake')),
          FilledButton(
            onPressed: () => Navigator.pop(ctx, true),
            child: Text(dup != null ? 'Register anyway' : 'Save'),
          ),
        ],
      ),
    );
    if (!mounted) return;
    if (save == true) {
      setState(() => _saving = true);
      try {
        await AppServices.repo.add(widget.name, cap.embedding, cap.thumbBmp);
        if (!mounted) return;
        Navigator.pop(context, true);
      } catch (e) {
        if (!mounted) return;
        setState(() => _saving = false);
        ScaffoldMessenger.of(context).showSnackBar(SnackBar(content: Text('Could not save: $e')));
        _dialogOpen = false;
        await controller.retake();
      }
    } else {
      _dialogOpen = false;
      await controller.retake();
    }
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      backgroundColor: Colors.black,
      appBar: AppBar(
        title: Text('Register: ${widget.name}'),
        actions: [switchCameraButton()],
      ),
      body: _saving
          ? const Center(child: CircularProgressIndicator())
          : Column(
              children: [
                Expanded(child: FaceScanView(controller: controller)),
                SafeArea(
                  top: false,
                  child: Padding(
                    padding: const EdgeInsets.fromLTRB(16, 12, 16, 16),
                    child: AnimatedBuilder(
                      animation: controller,
                      builder: (context, _) {
                        final ready = controller.canCapture;
                        final pending = controller.capturePending;
                        return SizedBox(
                          width: double.infinity,
                          height: 56,
                          child: FilledButton.icon(
                            onPressed: ready ? controller.captureNow : null,
                            icon: pending
                                ? const SizedBox(
                                    width: 20, height: 20, child: CircularProgressIndicator(strokeWidth: 2.5))
                                : const Icon(Icons.photo_camera),
                            label: Text(
                              ready
                                  ? 'Capture'
                                  : pending
                                      ? 'Verifying live face…'
                                      : 'Position your face in the frame',
                              style: const TextStyle(fontSize: 18),
                            ),
                          ),
                        );
                      },
                    ),
                  ),
                ),
              ],
            ),
    );
  }
}

/// Asks for the person's name, then opens [RegisterScreen].
Future<bool> startRegistration(BuildContext context) async {
  if (AppServices.repo.isFull) {
    ScaffoldMessenger.of(context).showSnackBar(
      const SnackBar(content: Text('Limit of $kMaxFaces faces reached. Delete someone first.')),
    );
    return false;
  }
  final name = await showDialog<String>(context: context, builder: (_) => const _NameDialog());
  if (name == null || !context.mounted) return false;
  final ok = await Navigator.push<bool>(
    context,
    MaterialPageRoute(builder: (_) => RegisterScreen(name: name)),
  );
  if (ok == true && context.mounted) {
    ScaffoldMessenger.of(context).showSnackBar(SnackBar(content: Text('"$name" registered')));
  }
  return ok == true;
}

class _NameDialog extends StatefulWidget {
  const _NameDialog();

  @override
  State<_NameDialog> createState() => _NameDialogState();
}

class _NameDialogState extends State<_NameDialog> {
  final _form = GlobalKey<FormState>();
  final _ctrl = TextEditingController();

  @override
  void dispose() {
    _ctrl.dispose();
    super.dispose();
  }

  void _submit() {
    if (_form.currentState!.validate()) Navigator.pop(context, _ctrl.text.trim());
  }

  @override
  Widget build(BuildContext context) {
    return AlertDialog(
      title: const Text('New person'),
      content: Form(
        key: _form,
        child: TextFormField(
          controller: _ctrl,
          autofocus: true,
          maxLength: 40,
          textCapitalization: TextCapitalization.words,
          decoration: const InputDecoration(labelText: 'Full name / ID'),
          validator: (v) => (v == null || v.trim().isEmpty) ? 'Enter a name' : null,
          onFieldSubmitted: (_) => _submit(),
        ),
      ),
      actions: [
        TextButton(onPressed: () => Navigator.pop(context), child: const Text('Cancel')),
        FilledButton(onPressed: _submit, child: const Text('Continue')),
      ],
    );
  }
}
