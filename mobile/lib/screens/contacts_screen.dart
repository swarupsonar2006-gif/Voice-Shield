import 'package:file_picker/file_picker.dart';
import 'package:flutter/material.dart';

import '../models/risk_report.dart';
import '../providers/shield_settings.dart';
import '../services/api_service.dart';

/// Trusted-contact voiceprint enrollment (embeddings stored only, never raw audio).
class ContactsScreen extends StatefulWidget {
  final ShieldSettings settings;

  const ContactsScreen({super.key, required this.settings});

  @override
  State<ContactsScreen> createState() => _ContactsScreenState();
}

class _ContactsScreenState extends State<ContactsScreen> {
  List<SpeakerContact> _contacts = const [];
  bool _available = false;
  String? _message;
  bool _loading = false;

  ApiService get _api => ApiService(
        baseUrl: widget.settings.apiBaseUrl,
        apiKey: widget.settings.apiKey,
      );

  @override
  void initState() {
    super.initState();
    _refresh();
  }

  Future<void> _refresh() async {
    setState(() => _loading = true);
    try {
      final res = await _api.listSpeakers();
      setState(() {
        _available = res.available;
        _contacts = res.contacts;
        _message = res.available ? null : res.reason;
      });
    } catch (e) {
      setState(() => _message = e.toString());
    } finally {
      if (mounted) setState(() => _loading = false);
    }
  }

  Future<void> _enrollDialog() async {
    final idCtrl = TextEditingController();
    final labelCtrl = TextEditingController();
    final picked = await FilePicker.platform.pickFiles(
      type: FileType.custom,
      allowedExtensions: ['wav', 'mp3', 'flac', 'ogg', 'm4a', 'mp4', '3gp', 'opus', 'aac', 'webm'],
    );
    final filePath = picked?.files.single.path;
    if (filePath == null || !mounted) return;

    final confirmed = await showDialog<bool>(
      context: context,
      builder: (ctx) => AlertDialog(
        title: const Text('Enroll Trusted Contact'),
        content: Column(
          mainAxisSize: MainAxisSize.min,
          children: [
            TextField(controller: idCtrl, decoration: const InputDecoration(labelText: 'Contact ID (e.g. dad)')),
            TextField(controller: labelCtrl, decoration: const InputDecoration(labelText: 'Display Name (e.g. Dad)')),
          ],
        ),
        actions: [
          TextButton(onPressed: () => Navigator.pop(ctx, false), child: const Text('Cancel')),
          FilledButton(onPressed: () => Navigator.pop(ctx, true), child: const Text('Enroll')),
        ],
      ),
    );
    if (confirmed != true || idCtrl.text.trim().isEmpty) return;

    try {
      final res = await _api.enrollSpeaker(
        contactId: idCtrl.text,
        label: labelCtrl.text.isEmpty ? idCtrl.text : labelCtrl.text,
        filePath: filePath,
      );
      setState(() => _message = 'Status: ${res['status']}');
      await _refresh();
    } catch (e) {
      setState(() => _message = e.toString());
    }
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      body: RefreshIndicator(
        onRefresh: _refresh,
        child: ListView(
          padding: const EdgeInsets.all(16),
          children: [
            const Text(
              'Only mathematical voiceprint vectors are saved — never raw voice recordings.',
              style: TextStyle(fontSize: 12, color: Colors.white60),
            ),
            if (_message != null) ...[
              const SizedBox(height: 8),
              Text(_message!, style: const TextStyle(color: Colors.amberAccent, fontSize: 12)),
            ],
            const SizedBox(height: 12),
            if (_loading) const LinearProgressIndicator(),
            if (!_loading && _contacts.isEmpty)
              const Padding(
                padding: EdgeInsets.symmetric(vertical: 32),
                child: Center(child: Text('No trusted voiceprints enrolled yet.')),
              ),
            ..._contacts.map(
              (c) => Card(
                child: ListTile(
                  leading: const Icon(Icons.record_voice_over),
                  title: Text(c.label),
                  subtitle: Text('ID: ${c.contactId} • ${c.embeddingDim}-D embedding'),
                  trailing: IconButton(
                    icon: const Icon(Icons.delete_outline),
                    onPressed: () async {
                      await _api.deleteSpeaker(c.contactId);
                      await _refresh();
                    },
                  ),
                ),
              ),
            ),
          ],
        ),
      ),
      floatingActionButton: FloatingActionButton.extended(
        onPressed: _available ? _enrollDialog : null,
        icon: const Icon(Icons.person_add),
        label: const Text('Enroll'),
      ),
    );
  }
}
