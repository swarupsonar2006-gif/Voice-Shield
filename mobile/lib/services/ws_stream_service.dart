import 'dart:async';
import 'dart:convert';
import 'dart:typed_data';

import 'package:web_socket_channel/web_socket_channel.dart';

import '../models/risk_report.dart';
import '../utils/config.dart';

/// Streams raw 16 kHz mono PCM16 bytes to `/ws/stream` and emits live verdicts.
class WsStreamService {
  WebSocketChannel? _channel;
  StreamSubscription? _sub;
  final _resultsController = StreamController<StreamChunkResult>.broadcast();
  final _errorsController = StreamController<String>.broadcast();

  Stream<StreamChunkResult> get results => _resultsController.stream;
  Stream<String> get errors => _errorsController.stream;
  bool get isConnected => _channel != null;

  void connect({required String apiBaseUrl, String apiKey = ''}) {
    disconnect();
    final wsUrl = AppConfig.deriveWsUrl(apiBaseUrl, apiKey: apiKey);
    final channel = WebSocketChannel.connect(Uri.parse(wsUrl));
    _channel = channel;

    _sub = channel.stream.listen(
      (dynamic message) {
        try {
          final map = jsonDecode(message as String) as Map<String, dynamic>;
          if (map.containsKey('error')) {
            _errorsController.add(map['error'].toString());
            return;
          }
          _resultsController.add(StreamChunkResult.fromJson(map));
        } catch (e) {
          _errorsController.add('Malformed stream response: $e');
        }
      },
      onError: (Object err) => _errorsController.add(err.toString()),
      onDone: () => _channel = null,
    );
  }

  void sendPcm16(Uint8List bytes) {
    if (_channel == null || bytes.isEmpty) return;
    // Backend expects even byte count (16-bit signed LE samples)
    if (bytes.length.isOdd) {
      _channel!.sink.add(bytes.sublist(0, bytes.length - 1));
    } else {
      _channel!.sink.add(bytes);
    }
  }

  void disconnect() {
    _sub?.cancel();
    _sub = null;
    _channel?.sink.close();
    _channel = null;
  }

  void dispose() {
    disconnect();
    _resultsController.close();
    _errorsController.close();
  }
}
