import 'package:file_picker/file_picker.dart';
import 'package:flutter/material.dart';

import '../models/risk_report.dart';
import '../providers/shield_settings.dart';
import '../services/api_service.dart';
import 'alert_card_screen.dart';

/// Share-to-Scan / File Upload tab for WhatsApp/Telegram voice notes & call recordings.
class ScanScreen extends StatefulWidget {
  final ShieldSettings settings;

  const ScanScreen({super.key, required this.settings});

  @override
  State<ScanScreen> createState() => _ScanScreenState();
}

class _ScanScreenState extends State<ScanScreen> {
  final _transcriptCtrl = TextEditingController();
  final _contactIdCtrl = TextEditingController();
  String? _selectedPath;
  bool _loading = false;
  String? _error;
  AnalysisReport? _report;

  ApiService get _api => ApiService(
        baseUrl: widget.settings.apiBaseUrl,
        apiKey: widget.settings.apiKey,
      );

  @override
  void dispose() {
    _transcriptCtrl.dispose();
    _contactIdCtrl.dispose();
    super.dispose();
  }

  Future<void> _pickFile() async {
    final result = await FilePicker.platform.pickFiles(
      type: FileType.custom,
      allowedExtensions: ['wav', 'mp3', 'flac', 'ogg', 'm4a', 'mp4', '3gp', 'opus', 'aac', 'webm'],
    );
    if (result != null && result.files.single.path != null) {
      setState(() {
        _selectedPath = result.files.single.path;
        _error = null;
      });
    }
  }

  Future<void> _scan() async {
    final path = _selectedPath;
    if (path == null) {
      setState(() => _error = 'Pick an audio clip first.');
      return;
    }
    setState(() {
      _loading = true;
      _error = null;
    });
    try {
      final report = await _api.analyzeFile(
        filePath: path,
        transcript: _transcriptCtrl.text,
        contactId: _contactIdCtrl.text,
        language: widget.settings.language,
      );
      setState(() => _report = report);
    } catch (e) {
      setState(() => _error = e.toString());
    } finally {
      if (mounted) setState(() => _loading = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    return ListView(
      padding: const EdgeInsets.all(16),
      children: [
        Card(
          child: Padding(
            padding: const EdgeInsets.all(16),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: [
                const Text(
                  'Scan Voice Note or Call Recording',
                  style: TextStyle(fontSize: 16, fontWeight: FontWeight.bold),
                ),
                const SizedBox(height: 6),
                const Text(
                  'Audio is analyzed in memory and deleted right after scoring.',
                  style: TextStyle(fontSize: 12, color: Colors.white60),
                ),
                const SizedBox(height: 12),
                OutlinedButton.icon(
                  onPressed: _loading ? null : _pickFile,
                  icon: const Icon(Icons.audio_file),
                  label: Text(_selectedPath ?? 'Choose Audio File (.wav/.mp3/.m4a/.ogg)'),
                ),
                const SizedBox(height: 10),
                TextField(
                  controller: _contactIdCtrl,
                  decoration: const InputDecoration(
                    labelText: 'Optional contact ID (e.g. dad)',
                    border: OutlineInputBorder(),
                    isDense: true,
                  ),
                ),
                const SizedBox(height: 10),
                TextField(
                  controller: _transcriptCtrl,
                  maxLines: 2,
                  decoration: const InputDecoration(
                    labelText: 'Optional transcript / message text (en/hi/mr)',
                    border: OutlineInputBorder(),
                    isDense: true,
                  ),
                ),
                const SizedBox(height: 12),
                FilledButton.icon(
                  onPressed: _loading ? null : _scan,
                  icon: _loading
                      ? const SizedBox(
                          width: 16,
                          height: 16,
                          child: CircularProgressIndicator(strokeWidth: 2),
                        )
                      : const Icon(Icons.shield),
                  label: Text(_loading ? 'Analyzing...' : 'Scan Audio'),
                ),
                if (_error != null) ...[
                  const SizedBox(height: 10),
                  Text(_error!, style: const TextStyle(color: Colors.redAccent)),
                ],
              ],
            ),
          ),
        ),
        if (_report != null) ...[
          const SizedBox(height: 12),
          AlertCardView(
            card: _report!.riskCard,
            windowScores: _report!.windowScores,
            threshold: _report!.threshold,
            trustedCallbackNumber: widget.settings.trustedCallbackNumber,
            apiService: _api,
            language: widget.settings.language,
          ),
        ],
      ],
    );
  }
}
