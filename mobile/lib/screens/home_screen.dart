import 'package:flutter/material.dart';

import '../providers/shield_settings.dart';
import 'contacts_screen.dart';
import 'history_screen.dart';
import 'live_shield_screen.dart';
import 'scan_screen.dart';

class HomeScreen extends StatefulWidget {
  final ShieldSettings settings;

  const HomeScreen({super.key, required this.settings});

  @override
  State<HomeScreen> createState() => _HomeScreenState();
}

class _HomeScreenState extends State<HomeScreen> {
  int _index = 0;

  void _openSettings() {
    final urlCtrl = TextEditingController(text: widget.settings.apiBaseUrl);
    final keyCtrl = TextEditingController(text: widget.settings.apiKey);
    final cbCtrl = TextEditingController(text: widget.settings.trustedCallbackNumber);
    String lang = widget.settings.language;

    showDialog<void>(
      context: context,
      builder: (ctx) => StatefulBuilder(
        builder: (ctx, setLocal) => AlertDialog(
          title: const Text('Voice Shield Settings'),
          content: SingleChildScrollView(
            child: Column(
              mainAxisSize: MainAxisSize.min,
              children: [
                TextField(
                  controller: urlCtrl,
                  decoration: const InputDecoration(labelText: 'Backend URL'),
                ),
                TextField(
                  controller: keyCtrl,
                  decoration: const InputDecoration(labelText: 'API Key (optional)'),
                  obscureText: true,
                ),
                TextField(
                  controller: cbCtrl,
                  decoration: const InputDecoration(labelText: 'Trusted callback phone #'),
                  keyboardType: TextInputType.phone,
                ),
                const SizedBox(height: 12),
                DropdownButtonFormField<String>(
                  value: lang,
                  decoration: const InputDecoration(labelText: 'Alert / Challenge language'),
                  items: const [
                    DropdownMenuItem(value: 'en', child: Text('English')),
                    DropdownMenuItem(value: 'hi', child: Text('Hindi (हिंदी)')),
                    DropdownMenuItem(value: 'mr', child: Text('Marathi (मराठी)')),
                  ],
                  onChanged: (v) => setLocal(() => lang = v ?? 'en'),
                ),
              ],
            ),
          ),
          actions: [
            TextButton(onPressed: () => Navigator.pop(ctx), child: const Text('Cancel')),
            FilledButton(
              onPressed: () async {
                await widget.settings.update(
                  apiBaseUrl: urlCtrl.text,
                  apiKey: keyCtrl.text,
                  language: lang,
                  trustedCallbackNumber: cbCtrl.text,
                );
                if (ctx.mounted) Navigator.pop(ctx);
              },
              child: const Text('Save'),
            ),
          ],
        ),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    return ListenableBuilder(
      listenable: widget.settings,
      builder: (context, _) {
        final pages = [
          ScanScreen(settings: widget.settings),
          LiveShieldScreen(settings: widget.settings),
          ContactsScreen(settings: widget.settings),
          HistoryScreen(settings: widget.settings),
        ];

        return Scaffold(
          appBar: AppBar(
            title: const Text('Voice Shield'),
            actions: [
              IconButton(
                onPressed: _openSettings,
                icon: const Icon(Icons.settings),
                tooltip: 'Settings',
              ),
            ],
          ),
          body: IndexedStack(index: _index, children: pages),
          bottomNavigationBar: NavigationBar(
            selectedIndex: _index,
            onDestinationSelected: (i) => setState(() => _index = i),
            destinations: const [
              NavigationDestination(icon: Icon(Icons.audio_file), label: 'Scan'),
              NavigationDestination(icon: Icon(Icons.shield), label: 'Live'),
              NavigationDestination(icon: Icon(Icons.contacts), label: 'Contacts'),
              NavigationDestination(icon: Icon(Icons.history), label: 'History'),
            ],
          ),
        );
      },
    );
  }
}
