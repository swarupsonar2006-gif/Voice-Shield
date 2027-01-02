# Voice Shield — Flutter Mobile MVP (`mobile/`)

> **Status:** Code-complete Dart 3 / Flutter 3.x scaffold. Flutter SDK was not installed during automated setup, so run the steps below on your machine to generate platform folders (`android/`, `ios/`), resolve packages, and build/test on a real Android phone.

## Quick Setup (Once Flutter SDK is Installed)

```bash
cd mobile
flutter create --org in.voiceshield --project-name voice_shield .
flutter pub get
flutter analyze
flutter run
```

## Android Permissions (`android/app/src/main/AndroidManifest.xml`)

Add inside `<manifest>`:

```xml
<uses-permission android:name="android.permission.INTERNET" />
<uses-permission android:name="android.permission.RECORD_AUDIO" />
```

### Optional: Share-to-Scan from WhatsApp / Telegram
Add inside `<activity android:name=".MainActivity">`:

```xml
<intent-filter>
  <action android:name="android.intent.action.SEND" />
  <category android:name="android.intent.category.DEFAULT" />
  <data android:mimeType="audio/*" />
</intent-filter>
```

Then uncomment `receive_sharing_intent` in `pubspec.yaml` and route shared audio paths straight into `ScanScreen`.

## Connecting a Real Phone to Your Laptop Backend

1. Start the backend on your laptop:
   ```powershell
   cd "C:\voice shield\backend"
   uvicorn app.main:app --host 0.0.0.0 --port 8000
   ```
2. Find your laptop's LAN IP (`ipconfig` → IPv4, e.g. `192.168.1.10`).
3. Open **Settings** (gear icon in the app) and set:
   - API URL: `http://192.168.1.10:8000`
   - Optional API Key (must match `API_KEY` in `.env` if set)
   - Language: `en`, `hi`, or `mr`

> **Android Call-Audio Note:** Android 10+ blocks normal apps from capturing downlink cellular call audio directly. This MVP focuses on **Share-to-Scan** (WhatsApp/Telegram voice notes & recordings) + **manual Speakerphone / Mic Shield Mode** — fully compliant with Android permissions without root.
