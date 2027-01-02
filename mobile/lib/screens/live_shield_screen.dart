import 'dart:async';
import 'dart:typed_data';

import 'package:flutter/material.dart';
import 'package:record/record.dart';

import '../models/risk_report.dart';
import '../providers/shield_settings.dart';
import '../services/api_service.dart';
import '../services/ws_stream_service.dart';
import '../utils/config.dart';
import '../widgets/risk_gauge.dart';

/// Manual Speakerphone / Mic Shield tab streaming 16 kHz PCM16 over WebSocket.
class LiveShieldScreen extends StatefulWidget {
  final ShieldSettings settings;

  const LiveShieldScreen({super.key, required this.settings});

  @override
  State<LiveShieldScreen> createState() => _LiveShieldScreenState();
}

class _LiveShieldScreenState extends State<LiveShieldScreen> {
  final _recorder = AudioRecorder();
  final _ws = WsStreamService();
  StreamSubscription<Uint8List>? _audioSub;
  StreamSubscription<StreamChunkResult>? _resultSub;
  StreamSubscription<String>? _errorSub;

  bool _active = false;
  StreamChunkResult? _latest;
  String? _statusMsg;

  @override
  void initState() {
    super.initState();
    _resultSub = _ws.results.listen((r) {
      if (mounted) setState(() => _latest = r);
    });
    _errorSub = _ws.errors.listen((err) {
      if (mounted) setState(() => _statusMsg = err);
    });
  }

  @override
  void dispose() {
    _stop();
    _resultSub?.cancel();
    _errorSub?.cancel();
    _ws.dispose();
    _recorder.dispose();
    super.dispose();
  }

  Future<void> _start() async {
    final permitted = await _recorder.hasPermission();
    if (!permitted) {
      setState(() => _statusMsg = 'Microphone permission denied.');
      return;
    }
    try {
      _ws.connect(
        apiBaseUrl: widget.settings.apiBaseUrl,
        apiKey: widget.settings.apiKey,
      );
      final stream = await _recorder.startStream(
        const RecordConfig(
          encoder: AudioEncoder.pcm16bits,
          sampleRate: AppConfig.sampleRate,
          numChannels: 1,
        ),
      );
      _audioSub = stream.listen(_ws.sendPcm16);
      setState(() {
        _active = true;
        _statusMsg = 'Listening via mic/speakerphone...';
      });
    } catch (e) {
      setState(() => _statusMsg = 'Failed to start live shield: $e');
    }
  }

  Future<void> _stop() async {
    await _audioSub?.cancel();
    _audioSub = null;
    if (await _recorder.isRecording()) {
      await _recorder.stop();
    }
    _ws.disconnect();
    if (mounted) {
      setState(() {
        _active = false;
        _statusMsg = 'Stopped.';
      });
    }
  }

  Future<void> _showChallenge() async {
    final api = ApiService(
      baseUrl: widget.settings.apiBaseUrl,
      apiKey: widget.settings.apiKey,
    );
    try {
      final ch = await api.getChallenge(lang: widget.settings.language);
      if (!mounted) return;
      showDialog<void>(
        context: context,
        builder: (ctx) => AlertDialog(
          title: const Text('Anti-AI Liveness Challenge'),
          content: Text('${ch.prompt}\n\n${ch.whatToWatchFor}'),
          actions: [
            TextButton(onPressed: () => Navigator.pop(ctx), child: const Text('OK')),
          ],
        ),
      );
    } catch (e) {
      if (mounted) setState(() => _statusMsg = 'Challenge error: $e');
    }
  }

  @override
  Widget build(BuildContext context) {
    final latest = _latest;
    final pct = latest == null ? 0 : (latest.score * 100).round();
    final level = latest == null || latest.skipped
        ? 'LOW'
        : (pct >= 65 ? 'HIGH' : (pct >= 35 ? 'MEDIUM' : 'LOW'));

    return Padding(
      padding: const EdgeInsets.all(16),
      child: Column(
        children: [
          Card(
            child: Padding(
              padding: const EdgeInsets.all(20),
              child: Column(
                children: [
                  RiskGauge(score: pct, level: level),
                  const SizedBox(height: 12),
                  Text(
                    latest == null
                        ? 'Put suspicious call on speakerphone, then start Live Shield.'
                        : (latest.skipped
                            ? 'Silence skipped by Silero VAD'
                            : (latest.isFake
                                ? '⚠️ Synthetic voice artifacts detected!'
                                : 'No spoof artifacts in latest window')),
                    textAlign: TextAlign.center,
                    style: const TextStyle(fontSize: 14),
                  ),
                  if (latest?.spliceDetected == true) ...[
                    const SizedBox(height: 8),
                    const Text(
                      'Splice alert: sudden acoustic jump detected!',
                      style: TextStyle(color: Colors.orangeAccent),
                    ),
                  ],
                  const SizedBox(height: 16),
                  Wrap(
                    spacing: 12,
                    children: [
                      FilledButton.icon(
                        onPressed: _active ? _stop : _start,
                        icon: Icon(_active ? Icons.stop : Icons.mic),
                        label: Text(_active ? 'Stop Shield' : 'Start Shield'),
                      ),
                      OutlinedButton.icon(
                        onPressed: _showChallenge,
                        icon: const Icon(Icons.quiz),
                        label: const Text('Challenge'),
                      ),
                    ],
                  ),
                  if (_statusMsg != null) ...[
                    const SizedBox(height: 10),
                    Text(_statusMsg!, style: const TextStyle(color: Colors.white60, fontSize: 12)),
                  ],
                ],
              ),
            ),
          ),
        ],
      ),
    );
  }
}
