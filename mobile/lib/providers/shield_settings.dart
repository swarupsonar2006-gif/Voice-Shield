import 'package:flutter/foundation.dart';
import 'package:shared_preferences/shared_preferences.dart';

import '../utils/config.dart';

/// Persisted user settings (API endpoint, optional key, language, callback number).
class ShieldSettings extends ChangeNotifier {
  static const _kBaseUrl = 'api_base_url';
  static const _kApiKey = 'api_key';
  static const _kLang = 'language';
  static const _kCallback = 'callback_number';

  String _apiBaseUrl = AppConfig.defaultApiBaseUrl;
  String _apiKey = '';
  String _language = AppConfig.defaultLanguage;
  String _trustedCallbackNumber = '';

  String get apiBaseUrl => _apiBaseUrl;
  String get apiKey => _apiKey;
  String get language => _language;
  String get trustedCallbackNumber => _trustedCallbackNumber;

  Future<void> load() async {
    final prefs = await SharedPreferences.getInstance();
    _apiBaseUrl = prefs.getString(_kBaseUrl) ?? AppConfig.defaultApiBaseUrl;
    _apiKey = prefs.getString(_kApiKey) ?? '';
    _language = prefs.getString(_kLang) ?? AppConfig.defaultLanguage;
    _trustedCallbackNumber = prefs.getString(_kCallback) ?? '';
    notifyListeners();
  }

  Future<void> update({
    required String apiBaseUrl,
    required String apiKey,
    required String language,
    required String trustedCallbackNumber,
  }) async {
    _apiBaseUrl = apiBaseUrl.trim().isEmpty
        ? AppConfig.defaultApiBaseUrl
        : apiBaseUrl.trim();
    _apiKey = apiKey.trim();
    _language = language;
    _trustedCallbackNumber = trustedCallbackNumber.trim();
    final prefs = await SharedPreferences.getInstance();
    await prefs.setString(_kBaseUrl, _apiBaseUrl);
    await prefs.setString(_kApiKey, _apiKey);
    await prefs.setString(_kLang, _language);
    await prefs.setString(_kCallback, _trustedCallbackNumber);
    notifyListeners();
  }
}
