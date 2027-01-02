import 'package:flutter/material.dart';

import '../models/risk_report.dart';
import '../providers/shield_settings.dart';
import '../services/api_service.dart';

/// Metadata-only alert history fetched from GET /alerts.
class HistoryScreen extends StatefulWidget {
  final ShieldSettings settings;

  const HistoryScreen({super.key, required this.settings});

  @override
  State<HistoryScreen> createState() => _HistoryScreenState();
}

class _HistoryScreenState extends State<HistoryScreen> {
  List<AlertRecord> _alerts = const [];
  String? _error;
  bool _loading = false;

  ApiService get _api => ApiService(
        baseUrl: widget.settings.apiBaseUrl,
        apiKey: widget.settings.apiKey,
      );

  @override
  void initState() {
    super.initState();
    _load();
  }

  Future<void> _load() async {
    setState(() {
      _loading = true;
      _error = null;
    });
    try {
      final list = await _api.getAlerts(limit: 50);
      setState(() => _alerts = list);
    } catch (e) {
      setState(() => _error = e.toString());
    } finally {
      if (mounted) setState(() => _loading = false);
    }
  }

  Color _badgeColor(String level) {
    switch (level.toUpperCase()) {
      case 'HIGH':
        return Colors.redAccent;
      case 'MEDIUM':
        return Colors.amber;
      default:
        return Colors.greenAccent;
    }
  }

  @override
  Widget build(BuildContext context) {
    return RefreshIndicator(
      onRefresh: _load,
      child: ListView(
        padding: const EdgeInsets.all(16),
        children: [
          if (_loading) const LinearProgressIndicator(),
          if (_error != null)
            Text(_error!, style: const TextStyle(color: Colors.redAccent)),
          if (!_loading && _error == null && _alerts.isEmpty)
            const Padding(
              padding: EdgeInsets.symmetric(vertical: 32),
              child: Center(child: Text('No scans logged yet.')),
            ),
          ..._alerts.map(
            (a) => Card(
              child: ListTile(
                leading: CircleAvatar(
                  backgroundColor: _badgeColor(a.riskLevel).withOpacity(0.2),
                  child: Text(
                    '${a.riskScore}',
                    style: TextStyle(color: _badgeColor(a.riskLevel), fontWeight: FontWeight.bold),
                  ),
                ),
                title: Text(a.filename ?? a.source),
                subtitle: Text(
                  '${a.riskLevel} • ${a.createdAt}\n${a.reasons.isEmpty ? "No alerts triggered." : a.reasons.first}',
                ),
                isThreeLine: true,
              ),
            ),
          ),
        ],
      ),
    );
  }
}
