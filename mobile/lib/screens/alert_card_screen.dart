import 'package:flutter/material.dart';
import 'package:url_launcher/url_launcher.dart';

import '../models/risk_report.dart';
import '../services/api_service.dart';
import '../widgets/risk_gauge.dart';
import '../widgets/timeline_bar.dart';

/// Explainable Alert Card showing WHY a call/clip was flagged and next actions.
class AlertCardView extends StatelessWidget {
  final RiskCard card;
  final List<double?> windowScores;
  final double threshold;
  final String trustedCallbackNumber;
  final ApiService apiService;
  final String language;

  const AlertCardView({
    super.key,
    required this.card,
    required this.windowScores,
    required this.threshold,
    required this.trustedCallbackNumber,
    required this.apiService,
    required this.language,
  });

  Future<void> _showChallenge(BuildContext context) async {
    try {
      final challenge = await apiService.getChallenge(lang: language);
      if (!context.mounted) return;
      showDialog<void>(
        context: context,
        builder: (ctx) => AlertDialog(
          title: const Text('Live Liveness Challenge'),
          content: Column(
            mainAxisSize: MainAxisSize.min,
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Text(
                challenge.prompt,
                style: const TextStyle(fontSize: 16, fontWeight: FontWeight.bold),
              ),
              const SizedBox(height: 12),
              Text(challenge.instruction),
              const SizedBox(height: 8),
              Text(
                'Watch for: ${challenge.whatToWatchFor}',
                style: const TextStyle(color: Colors.amberAccent, fontSize: 13),
              ),
              const SizedBox(height: 8),
              Text(
                challenge.safeWordTip,
                style: const TextStyle(color: Colors.white70, fontSize: 12),
              ),
            ],
          ),
          actions: [
            TextButton(onPressed: () => Navigator.pop(ctx), child: const Text('Close')),
          ],
        ),
      );
    } catch (e) {
      if (!context.mounted) return;
      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(content: Text('Could not fetch challenge: $e')),
      );
    }
  }

  Future<void> _callBack(BuildContext context) async {
    final cleaned = trustedCallbackNumber.trim();
    if (cleaned.isEmpty) {
      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(content: Text('Set a trusted callback number in Settings first.')),
      );
      return;
    }
    final uri = Uri(scheme: 'tel', path: cleaned);
    await launchUrl(uri);
  }

  @override
  Widget build(BuildContext context) {
    return Card(
      child: Padding(
        padding: const EdgeInsets.all(16),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Row(
              children: [
                RiskGauge(score: card.riskScore, level: card.riskLevel),
                const SizedBox(width: 16),
                Expanded(
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Text(
                        'Signals: ${card.signalsTriggered.isEmpty ? "None triggered" : card.signalsTriggered.join(", ")}',
                        style: const TextStyle(fontWeight: FontWeight.w600),
                      ),
                      const SizedBox(height: 6),
                      if (card.spliceDetected)
                        Text(
                          'Splice jump near ${card.spliceTimestampsS.map((t) => "${t.toStringAsFixed(1)}s").join(", ")}',
                          style: const TextStyle(color: Colors.orangeAccent, fontSize: 12),
                        ),
                    ],
                  ),
                ),
              ],
            ),
            const SizedBox(height: 14),
            if (windowScores.isNotEmpty) ...[
              TimelineBar(scores: windowScores, threshold: threshold),
              const SizedBox(height: 14),
            ],
            if (card.reasons.isNotEmpty) ...[
              const Text('Why this was flagged', style: TextStyle(fontWeight: FontWeight.bold)),
              const SizedBox(height: 6),
              ...card.reasons.map(
                (r) => Padding(
                  padding: const EdgeInsets.only(bottom: 4),
                  child: Text('• $r', style: const TextStyle(fontSize: 13)),
                ),
              ),
              const SizedBox(height: 12),
            ],
            const Text('Recommended actions', style: TextStyle(fontWeight: FontWeight.bold)),
            const SizedBox(height: 6),
            ...card.recommendedActions.map(
              (a) => Padding(
                padding: const EdgeInsets.only(bottom: 4),
                child: Text('→ $a', style: const TextStyle(fontSize: 13, color: Colors.white70)),
              ),
            ),
            const SizedBox(height: 14),
            Wrap(
              spacing: 10,
              runSpacing: 8,
              children: [
                ElevatedButton.icon(
                  onPressed: () => _showChallenge(context),
                  icon: const Icon(Icons.verified_user),
                  label: const Text('Liveness Challenge'),
                ),
                OutlinedButton.icon(
                  onPressed: () => _callBack(context),
                  icon: const Icon(Icons.phone_forwarded),
                  label: const Text('Call Back Saved #'),
                ),
              ],
            ),
          ],
        ),
      ),
    );
  }
}
