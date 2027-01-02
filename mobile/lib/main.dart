import 'package:flutter/material.dart';

import 'providers/shield_settings.dart';
import 'screens/home_screen.dart';

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();
  final settings = ShieldSettings();
  await settings.load();
  runApp(VoiceShieldApp(settings: settings));
}

class VoiceShieldApp extends StatelessWidget {
  final ShieldSettings settings;

  const VoiceShieldApp({super.key, required this.settings});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'Voice Shield',
      debugShowCheckedModeBanner: false,
      theme: ThemeData(
        useMaterial3: true,
        colorScheme: ColorScheme.fromSeed(
          seedColor: const Color(0xFF1F6FEB),
          brightness: Brightness.dark,
        ),
      ),
      home: HomeScreen(settings: settings),
    );
  }
}
