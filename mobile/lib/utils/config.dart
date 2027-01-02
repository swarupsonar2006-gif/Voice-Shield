/// Default connection & detection configuration for Voice Shield mobile app.
class AppConfig {
  /// Default LAN URL for Android emulator (10.0.2.2 maps to host localhost).
  /// Override inside the in-app Settings dialog for a physical device.
  static const String defaultApiBaseUrl = 'http://10.0.2.2:8000';
  static const String defaultLanguage = 'en';
  static const int sampleRate = 16000;

  static String deriveWsUrl(String apiBaseUrl, {String apiKey = ''}) {
    final trimmed = apiBaseUrl.trim().replaceAll(RegExp(r'/$'), '');
    final wsBase = trimmed.startsWith('https://')
        ? trimmed.replaceFirst('https://', 'wss://')
        : trimmed.replaceFirst('http://', 'ws://');
    if (apiKey.trim().isEmpty) {
      return '$wsBase/ws/stream';
    }
    final encoded = Uri.encodeQueryComponent(apiKey.trim());
    return '$wsBase/ws/stream?api_key=$encoded';
  }
}
