/// Data models mirroring the Voice Shield FastAPI Phase 5 JSON contracts.
class RiskCard {
  final int riskScore;
  final String riskLevel; // LOW | MEDIUM | HIGH
  final List<String> signalsAvailable;
  final List<String> signalsTriggered;
  final List<String> escalationRules;
  final bool spliceDetected;
  final List<double> spliceTimestampsS;
  final List<String> reasons;
  final List<String> recommendedActions;

  const RiskCard({
    required this.riskScore,
    required this.riskLevel,
    required this.signalsAvailable,
    required this.signalsTriggered,
    required this.escalationRules,
    required this.spliceDetected,
    required this.spliceTimestampsS,
    required this.reasons,
    required this.recommendedActions,
  });

  factory RiskCard.fromJson(Map<String, dynamic> json) {
    return RiskCard(
      riskScore: (json['risk_score'] as num?)?.toInt() ?? 0,
      riskLevel: (json['risk_level'] as String?) ?? 'LOW',
      signalsAvailable: _strList(json['signals_available']),
      signalsTriggered: _strList(json['signals_triggered']),
      escalationRules: _strList(json['escalation_rules']),
      spliceDetected: json['splice_detected'] == true,
      spliceTimestampsS: (json['splice_timestamps_s'] as List<dynamic>? ?? [])
          .map((e) => (e as num).toDouble())
          .toList(),
      reasons: _strList(json['reasons']),
      recommendedActions: _strList(json['recommended_actions']),
    );
  }
}

class AnalysisReport {
  final String filename;
  final String status;
  final bool isFake;
  final double confidence;
  final double durationSeconds;
  final int numWindows;
  final int scoredWindows;
  final int skippedWindows;
  final List<double?> windowScores;
  final double threshold;
  final double avgLatencyMs;
  final bool vadEnabled;
  final RiskCard riskCard;

  const AnalysisReport({
    required this.filename,
    required this.status,
    required this.isFake,
    required this.confidence,
    required this.durationSeconds,
    required this.numWindows,
    required this.scoredWindows,
    required this.skippedWindows,
    required this.windowScores,
    required this.threshold,
    required this.avgLatencyMs,
    required this.vadEnabled,
    required this.riskCard,
  });

  factory AnalysisReport.fromJson(Map<String, dynamic> json) {
    return AnalysisReport(
      filename: (json['filename'] as String?) ?? 'audio.wav',
      status: (json['status'] as String?) ?? 'analyzed',
      isFake: json['is_fake'] == true,
      confidence: (json['confidence'] as num?)?.toDouble() ?? 0.0,
      durationSeconds: (json['duration_seconds'] as num?)?.toDouble() ?? 0.0,
      numWindows: (json['num_windows'] as num?)?.toInt() ?? 0,
      scoredWindows: (json['scored_windows'] as num?)?.toInt() ?? 0,
      skippedWindows: (json['skipped_windows'] as num?)?.toInt() ?? 0,
      windowScores: (json['window_scores'] as List<dynamic>? ?? [])
          .map((e) => e == null ? null : (e as num).toDouble())
          .toList(),
      threshold: (json['threshold'] as num?)?.toDouble() ?? 0.5,
      avgLatencyMs: (json['avg_latency_ms'] as num?)?.toDouble() ?? 0.0,
      vadEnabled: json['vad_enabled'] == true,
      riskCard: RiskCard.fromJson(
        (json['risk_card'] as Map<String, dynamic>?) ?? const {},
      ),
    );
  }
}

class AlertRecord {
  final int id;
  final String createdAt;
  final String source;
  final String? filename;
  final int riskScore;
  final String riskLevel;
  final bool scamTriggered;
  final bool spliceDetected;
  final List<String> reasons;

  const AlertRecord({
    required this.id,
    required this.createdAt,
    required this.source,
    this.filename,
    required this.riskScore,
    required this.riskLevel,
    required this.scamTriggered,
    required this.spliceDetected,
    required this.reasons,
  });

  factory AlertRecord.fromJson(Map<String, dynamic> json) {
    return AlertRecord(
      id: (json['id'] as num?)?.toInt() ?? 0,
      createdAt: (json['created_at'] as String?) ?? '',
      source: (json['source'] as String?) ?? 'upload',
      filename: json['filename'] as String?,
      riskScore: (json['risk_score'] as num?)?.toInt() ?? 0,
      riskLevel: (json['risk_level'] as String?) ?? 'LOW',
      scamTriggered: json['scam_triggered'] == true,
      spliceDetected: json['splice_detected'] == true,
      reasons: _strList(json['reasons']),
    );
  }
}

class SpeakerContact {
  final String contactId;
  final String label;
  final int embeddingDim;

  const SpeakerContact({
    required this.contactId,
    required this.label,
    required this.embeddingDim,
  });

  factory SpeakerContact.fromJson(Map<String, dynamic> json) {
    return SpeakerContact(
      contactId: (json['contact_id'] as String?) ?? '',
      label: (json['label'] as String?) ?? '',
      embeddingDim: (json['embedding_dim'] as num?)?.toInt() ?? 0,
    );
  }
}

class LivenessChallenge {
  final String challengeId;
  final String language;
  final String challengeType;
  final String prompt;
  final String instruction;
  final String whatToWatchFor;
  final String safeWordTip;

  const LivenessChallenge({
    required this.challengeId,
    required this.language,
    required this.challengeType,
    required this.prompt,
    required this.instruction,
    required this.whatToWatchFor,
    required this.safeWordTip,
  });

  factory LivenessChallenge.fromJson(Map<String, dynamic> json) {
    return LivenessChallenge(
      challengeId: (json['challenge_id'] as String?) ?? '',
      language: (json['language'] as String?) ?? 'en',
      challengeType: (json['challenge_type'] as String?) ?? '',
      prompt: (json['prompt'] as String?) ?? '',
      instruction: (json['instruction'] as String?) ?? '',
      whatToWatchFor: (json['what_to_watch_for'] as String?) ?? '',
      safeWordTip: (json['safe_word_tip'] as String?) ?? '',
    );
  }
}

class StreamChunkResult {
  final String status; // analyzed | no_speech
  final bool skipped;
  final bool speechDetected;
  final bool isFake;
  final double score;
  final bool spliceDetected;

  const StreamChunkResult({
    required this.status,
    required this.skipped,
    required this.speechDetected,
    required this.isFake,
    required this.score,
    required this.spliceDetected,
  });

  factory StreamChunkResult.fromJson(Map<String, dynamic> json) {
    return StreamChunkResult(
      status: (json['status'] as String?) ?? 'analyzed',
      skipped: json['skipped'] == true,
      speechDetected: json['speech_detected'] == true,
      isFake: json['is_fake'] == true,
      score: (json['score'] as num?)?.toDouble() ?? 0.0,
      spliceDetected: json['splice_detected'] == true,
    );
  }
}

List<String> _strList(dynamic value) {
  if (value is List) {
    return value.map((e) => e.toString()).toList();
  }
  return const [];
}
