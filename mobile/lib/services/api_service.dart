import 'dart:convert';

import 'package:http/http.dart' as http;

import '../models/risk_report.dart';

/// REST client for the Voice Shield FastAPI backend.
class ApiService {
  final String baseUrl;
  final String apiKey;

  const ApiService({required this.baseUrl, this.apiKey = ''});

  String get _root => baseUrl.trim().replaceAll(RegExp(r'/$'), '');

  Map<String, String> get _headers => {
        if (apiKey.trim().isNotEmpty) 'X-API-Key': apiKey.trim(),
      };

  Future<Map<String, dynamic>> health() async {
    final res = await http.get(Uri.parse('$_root/health'), headers: _headers);
    return _decodeMap(res);
  }

  Future<AnalysisReport> analyzeFile({
    required String filePath,
    String? transcript,
    String? contactId,
    String language = 'auto',
  }) async {
    final req = http.MultipartRequest('POST', Uri.parse('$_root/analyze'));
    req.headers.addAll(_headers);
    req.fields['language'] = language;
    if (transcript != null && transcript.trim().isNotEmpty) {
      req.fields['transcript'] = transcript.trim();
    }
    if (contactId != null && contactId.trim().isNotEmpty) {
      req.fields['contact_id'] = contactId.trim();
    }
    req.files.add(await http.MultipartFile.fromPath('file', filePath));

    final streamed = await req.send();
    final res = await http.Response.fromStream(streamed);
    final data = _decodeMap(res);
    if (data.containsKey('error')) {
      throw Exception(data['error']);
    }
    return AnalysisReport.fromJson(data);
  }

  Future<List<AlertRecord>> getAlerts({int limit = 50, String? minRiskLevel}) async {
    final query = <String, String>{'limit': '$limit'};
    if (minRiskLevel != null && minRiskLevel.isNotEmpty) {
      query['min_risk_level'] = minRiskLevel;
    }
    final uri = Uri.parse('$_root/alerts').replace(queryParameters: query);
    final res = await http.get(uri, headers: _headers);
    final data = _decodeMap(res);
    final list = (data['alerts'] as List<dynamic>? ?? []);
    return list
        .map((e) => AlertRecord.fromJson(e as Map<String, dynamic>))
        .toList();
  }

  Future<({bool available, String? reason, List<SpeakerContact> contacts})>
      listSpeakers() async {
    final res = await http.get(Uri.parse('$_root/speakers'), headers: _headers);
    final data = _decodeMap(res);
    final contacts = (data['contacts'] as List<dynamic>? ?? [])
        .map((e) => SpeakerContact.fromJson(e as Map<String, dynamic>))
        .toList();
    return (
      available: data['available'] == true,
      reason: data['unavailable_reason'] as String?,
      contacts: contacts,
    );
  }

  Future<Map<String, dynamic>> enrollSpeaker({
    required String contactId,
    required String label,
    required String filePath,
  }) async {
    final req =
        http.MultipartRequest('POST', Uri.parse('$_root/speakers/enroll'));
    req.headers.addAll(_headers);
    req.fields['contact_id'] = contactId.trim();
    req.fields['label'] = label.trim();
    req.files.add(await http.MultipartFile.fromPath('file', filePath));
    final res = await http.Response.fromStream(await req.send());
    return _decodeMap(res);
  }

  Future<void> deleteSpeaker(String contactId) async {
    final res = await http.delete(
      Uri.parse('$_root/speakers/${Uri.encodeComponent(contactId)}'),
      headers: _headers,
    );
    if (res.statusCode >= 400) {
      throw Exception('Failed to delete contact (${res.statusCode})');
    }
  }

  Future<LivenessChallenge> getChallenge({String lang = 'en'}) async {
    final uri = Uri.parse('$_root/challenge').replace(queryParameters: {'lang': lang});
    final res = await http.get(uri, headers: _headers);
    return LivenessChallenge.fromJson(_decodeMap(res));
  }

  Map<String, dynamic> _decodeMap(http.Response res) {
    final decoded = jsonDecode(res.body);
    if (res.statusCode >= 400) {
      final msg = decoded is Map ? (decoded['detail'] ?? res.body) : res.body;
      throw Exception('API ${res.statusCode}: $msg');
    }
    return (decoded as Map).cast<String, dynamic>();
  }
}
