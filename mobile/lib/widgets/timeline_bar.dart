import 'package:flutter/material.dart';

/// Horizontal timeline showing per-window spoof probabilities.
/// Gray segments represent silence skipped by Silero VAD.
class TimelineBar extends StatelessWidget {
  final List<double?> scores;
  final double threshold;

  const TimelineBar({
    super.key,
    required this.scores,
    this.threshold = 0.5,
  });

  @override
  Widget build(BuildContext context) {
    if (scores.isEmpty) {
      return const Text(
        'No window scores available.',
        style: TextStyle(color: Colors.white54, fontSize: 12),
      );
    }

    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        const Text(
          'Timeline (1s hop — gray = VAD silence skipped)',
          style: TextStyle(fontSize: 12, color: Colors.white70),
        ),
        const SizedBox(height: 8),
        ClipRRect(
          borderRadius: BorderRadius.circular(6),
          child: SizedBox(
            height: 22,
            child: Row(
              children: scores.map((s) {
                final Color color;
                if (s == null) {
                  color = Colors.blueGrey.shade700;
                } else if (s >= threshold) {
                  color = Color.lerp(Colors.orange, Colors.redAccent, ((s - threshold) / (1 - threshold)).clamp(0, 1))!;
                } else {
                  color = Color.lerp(Colors.greenAccent.shade700, Colors.amber, (s / threshold).clamp(0, 1))!;
                }
                return Expanded(
                  child: Tooltip(
                    message: s == null ? 'Silence (skipped)' : '${(s * 100).toStringAsFixed(0)}% spoof',
                    child: Container(
                      margin: const EdgeInsets.symmetric(horizontal: 0.5),
                      color: color,
                    ),
                  ),
                );
              }).toList(),
            ),
          ),
        ),
      ],
    );
  }
}
