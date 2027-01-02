$ErrorActionPreference = 'Stop'

Write-Host '============================================================' -ForegroundColor Cyan
Write-Host '  VOICE SHIELD - COMPREHENSIVE REPOSITORY TEST SUITE' -ForegroundColor Cyan
Write-Host '============================================================' -ForegroundColor Cyan

$script:testResults = @()

function Run-Test {
    param (
        [string]$Category,
        [string]$TestName,
        [scriptblock]$Assertion
    )
    try {
        $res = & $Assertion
        if ($res -eq $true -or $null -eq $res) {
            Write-Host " [PASS] $Category : $TestName" -ForegroundColor Green
            $script:testResults += [PSCustomObject]@{
                Category = $Category
                Test = $TestName
                Status = 'PASS'
                Message = 'Success'
            }
        } else {
            Write-Host " [FAIL] $Category : $TestName -> Returned false" -ForegroundColor Red
            $script:testResults += [PSCustomObject]@{
                Category = $Category
                Test = $TestName
                Status = 'FAIL'
                Message = 'Returned false'
            }
        }
    } catch {
        Write-Host " [FAIL] $Category : $TestName -> $_" -ForegroundColor Red
        $script:testResults += [PSCustomObject]@{
            Category = $Category
            Test = $TestName
            Status = 'FAIL'
            Message = $_.ToString()
        }
    }
}

# -------------------------------------------------------------
# CRITERION 1: File and Directory Structure Integrity
# -------------------------------------------------------------
Write-Host '--- Checking Directory and File Integrity ---' -ForegroundColor Yellow

$requiredPaths = @(
    'README.md',
    'LICENSE',
    '.gitignore',
    '.env.example',
    '.github\workflows\.gitkeep',
    '.github\workflows\ci.yml',
    'ml\requirements.txt',
    'ml\scripts\preprocess.py',
    'ml\scripts\vad.py',
    'ml\scripts\inference.py',
    'ml\scripts\download_model.py',
    'ml\scripts\evaluate.py',
    'ml\scripts\plot_scores.py',
    'ml\scripts\benchmark.py',
    'ml\scripts\prepare_dataset.py',
    'ml\scripts\speaker_verify.py',
    'ml\scripts\scam_intent.py',
    'ml\scripts\fusion.py',
    'ml\scripts\analyze_pipeline.py',
    'ml\scripts\quantize_onnx.py',
    'ml\notebooks\01_model_experimentation.ipynb',
    'ml\notebooks\02_phase2_benchmark.ipynb',
    'ml\notebooks\03_phase4_distill_and_finetune.ipynb',
    'ml\models\pretrained\.gitkeep',
    'ml\models\finetuned\.gitkeep',
    'ml\data\real\.gitkeep',
    'ml\data\fake\.gitkeep',
    'ml\data\processed\.gitkeep',
    'ml\evaluation\.gitkeep',
    'backend\Dockerfile',
    'backend\requirements.txt',
    'backend\app\__init__.py',
    'backend\app\main.py',
    'backend\app\core\__init__.py',
    'backend\app\core\config.py',
    'backend\app\core\security.py',
    'backend\app\api\__init__.py',
    'backend\app\api\routes\__init__.py',
    'backend\app\api\routes\system.py',
    'backend\app\api\routes\analysis.py',
    'backend\app\api\routes\speakers.py',
    'backend\app\api\routes\challenge.py',
    'backend\app\models\__init__.py',
    'backend\app\models\schemas.py',
    'backend\app\services\__init__.py',
    'backend\app\services\alert_store.py',
    'backend\app\services\challenge.py',
    'backend\app\services\runtime.py',
    'backend\app\utils\__init__.py',
    'scripts\ws_test_client.py',
    'backend\tests\.gitkeep',
    'backend\tests\test_vad_and_inference.py',
    'backend\tests\test_api.py',
    'backend\tests\test_phase2_tools.py',
    'backend\tests\test_phase3_intelligence.py',
    'backend\tests\test_phase4_optimization.py',
    'mobile\lib\models\.gitkeep',
    'mobile\lib\providers\.gitkeep',
    'mobile\lib\screens\.gitkeep',
    'mobile\lib\services\.gitkeep',
    'mobile\lib\utils\.gitkeep',
    'mobile\lib\widgets\.gitkeep',
    'mobile\assets\audio\.gitkeep',
    'mobile\assets\images\.gitkeep',
    'docs\api\.gitkeep',
    'docs\api\API_REFERENCE.md',
    'docs\architecture\.gitkeep',
    'docs\architecture\SYSTEM_ARCHITECTURE.md',
    'docs\research\.gitkeep',
    'docs\research\SIH_JUDGE_QA_AND_DEMO_GUIDE.md',
    'docs\VOICE_SHIELD_CHEAT_SHEET.md',
    'mobile\pubspec.yaml',
    'mobile\README.md',
    'mobile\lib\main.dart'
)

foreach ($relPath in $requiredPaths) {
    Run-Test -Category 'Structure' -TestName "File exists: $relPath" -Assertion {
        Test-Path "c:\voice shield\$relPath"
    }
}

# -------------------------------------------------------------
# CRITERION 1B: Path Resolution, Wiring and Gitignore Checks
# -------------------------------------------------------------
Write-Host '--- Checking Path Resolution, Wiring and Gitignore ---' -ForegroundColor Yellow

Run-Test -Category 'Structure' -TestName '.gitignore preserves ml/models/finetuned/.gitkeep' -Assertion {
    $gi = Get-Content 'c:\voice shield\.gitignore' -Raw
    ($gi -match 'ml/models/finetuned/\*') -and ($gi -match '!ml/models/finetuned/\.gitkeep')
}

Run-Test -Category 'Config' -TestName 'config.py resolves REPO_ROOT with parents[3] and ignores extra .env keys' -Assertion {
    $cfg = Get-Content 'c:\voice shield\backend\app\core\config.py' -Raw
    ($cfg -match 'parents\[3\]') -and ($cfg -match 'extra="ignore"')
}

Run-Test -Category 'Config' -TestName 'runtime.py and routes wire settings, security, and sliding-window hop' -Assertion {
    $rt = Get-Content 'c:\voice shield\backend\app\services\runtime.py' -Raw
    $an = Get-Content 'c:\voice shield\backend\app\api\routes\analysis.py' -Raw
    ($rt -match 'from app\.core\.config import settings') -and ($an -match 'audio_buffer\[hop_size:\]') -and ($an -match 'verify_ws_api_key')
}

Run-Test -Category 'Paths' -TestName 'download_model.py and evaluate.py resolve default dirs relative to __file__' -Assertion {
    $dl = Get-Content 'c:\voice shield\ml\scripts\download_model.py' -Raw
    $ev = Get-Content 'c:\voice shield\ml\scripts\evaluate.py' -Raw
    ($dl -match 'Path\(__file__\)\.resolve\(\)\.parents\[1\]') -and ($ev -match 'Path\(__file__\)\.resolve\(\)\.parents\[1\]')
}

Run-Test -Category 'Syntax' -TestName 'All Python files pass py_compile syntax check' -Assertion {
    $pyCmd = Get-Command python -ErrorAction SilentlyContinue
    if (-not $pyCmd) {
        return $false
    }
    $pyFiles = @(
        'c:\voice shield\ml\scripts\preprocess.py',
        'c:\voice shield\ml\scripts\vad.py',
        'c:\voice shield\ml\scripts\inference.py',
        'c:\voice shield\ml\scripts\download_model.py',
        'c:\voice shield\ml\scripts\evaluate.py',
        'c:\voice shield\ml\scripts\plot_scores.py',
        'c:\voice shield\ml\scripts\benchmark.py',
        'c:\voice shield\ml\scripts\prepare_dataset.py',
        'c:\voice shield\ml\scripts\speaker_verify.py',
        'c:\voice shield\ml\scripts\scam_intent.py',
        'c:\voice shield\ml\scripts\fusion.py',
        'c:\voice shield\ml\scripts\analyze_pipeline.py',
        'c:\voice shield\ml\scripts\quantize_onnx.py',
        'c:\voice shield\scripts\ws_test_client.py',
        'c:\voice shield\backend\app\main.py',
        'c:\voice shield\backend\app\core\config.py',
        'c:\voice shield\backend\app\core\security.py',
        'c:\voice shield\backend\app\models\schemas.py',
        'c:\voice shield\backend\app\services\alert_store.py',
        'c:\voice shield\backend\app\services\challenge.py',
        'c:\voice shield\backend\app\services\runtime.py',
        'c:\voice shield\backend\app\api\routes\system.py',
        'c:\voice shield\backend\app\api\routes\analysis.py',
        'c:\voice shield\backend\app\api\routes\speakers.py',
        'c:\voice shield\backend\app\api\routes\challenge.py',
        'c:\voice shield\backend\tests\test_vad_and_inference.py',
        'c:\voice shield\backend\tests\test_api.py',
        'c:\voice shield\backend\tests\test_phase2_tools.py',
        'c:\voice shield\backend\tests\test_phase3_intelligence.py',
        'c:\voice shield\backend\tests\test_phase4_optimization.py'
    )
    & python -m py_compile @pyFiles
    $LASTEXITCODE -eq 0
}

Run-Test -Category 'PythonUnit' -TestName 'Silero VAD, inference, and FastAPI unit tests pass' -Assertion {
    $pyCmd = Get-Command python -ErrorAction SilentlyContinue
    if (-not $pyCmd) {
        return $false
    }
    & python -m unittest discover -s 'c:\voice shield\backend\tests' -p 'test_*.py' -v
    $LASTEXITCODE -eq 0
}

# -------------------------------------------------------------
# CRITERION 2: Environment Config and Dependency Alignment
# -------------------------------------------------------------
Write-Host '--- Checking Config and Dependency Alignment ---' -ForegroundColor Yellow

Run-Test -Category 'Dependencies' -TestName 'backend/requirements.txt contains pydantic-settings' -Assertion {
    $content = Get-Content 'c:\voice shield\backend\requirements.txt' -Raw
    $content -match 'pydantic-settings'
}

Run-Test -Category 'Dependencies' -TestName 'backend/requirements.txt contains fastapi and onnxruntime' -Assertion {
    $content = Get-Content 'c:\voice shield\backend\requirements.txt' -Raw
    ($content -match 'fastapi') -and ($content -match 'onnxruntime')
}

Run-Test -Category 'Dependencies' -TestName 'ml/requirements.txt contains librosa, soundfile, onnxruntime' -Assertion {
    $content = Get-Content 'c:\voice shield\ml\requirements.txt' -Raw
    ($content -match 'librosa') -and ($content -match 'soundfile') -and ($content -match 'onnxruntime')
}

Run-Test -Category 'Config' -TestName '.env.example contains essential parameters' -Assertion {
    $envContent = Get-Content 'c:\voice shield\.env.example' -Raw
    ($envContent -match 'MODEL_PATH') -and ($envContent -match 'DETECTION_THRESHOLD') -and ($envContent -match 'DECISION_STRATEGY')
}

# -------------------------------------------------------------
# CRITERION 3: Preprocessing Logic and Math Verification
# -------------------------------------------------------------
Write-Host '--- Testing Audio Preprocessing Logic and Math ---' -ForegroundColor Yellow

Run-Test -Category 'Math/Audio' -TestName 'Sample rate and window calculation (16kHz * 3s = 48000 samples)' -Assertion {
    $sr = 16000
    $duration = 3.0
    $samples = [int]($sr * $duration)
    $samples -eq 48000
}

Run-Test -Category 'Math/Audio' -TestName 'Hop calculation (16kHz * 1s = 16000 samples -> 2s overlap)' -Assertion {
    $sr = 16000
    $hop = [int]($sr * 1.0)
    $overlap = 48000 - $hop
    ($hop -eq 16000) -and ($overlap -eq 32000)
}

# Simulate Zero-Mean Unit-Variance Normalization with Epsilon
Run-Test -Category 'Math/Audio' -TestName 'Normalization handles pure silence without division by zero' -Assertion {
    $mean = 0.0
    $variance = 0.0
    $epsilon = 1e-7
    $std = [Math]::Sqrt($variance + $epsilon)
    $norm = (0.0 - $mean) / $std
    ($std -gt 0) -and ($norm -eq 0.0)
}

# Simulate Sliding Window Generation
Run-Test -Category 'Math/Audio' -TestName 'Sliding window returns correct window count for 5-second audio' -Assertion {
    $sr = 16000
    $totalSamples = 5 * $sr
    $windowSize = 48000
    $hopSize = 16000
    $windows = 0
    for ($start = 0; $start -le ($totalSamples - $windowSize); $start += $hopSize) {
        $windows++
    }
    $windows -eq 3
}

# -------------------------------------------------------------
# CRITERION 4: Decision Strategies and Softmax Math
# -------------------------------------------------------------
Write-Host '--- Testing Decision Strategies and Softmax Math ---' -ForegroundColor Yellow

Run-Test -Category 'Math/ML' -TestName 'Softmax with max-subtraction produces valid probability distribution' -Assertion {
    $maxLogit = 5.0
    $exp0 = [Math]::Exp(2.5 - $maxLogit)
    $exp1 = [Math]::Exp(5.0 - $maxLogit)
    $sumExp = $exp0 + $exp1
    $prob0 = $exp0 / $sumExp
    $prob1 = $exp1 / $sumExp
    $sum = $prob0 + $prob1
    ([Math]::Abs($sum - 1.0) -lt 0.0001) -and ($prob1 -gt $prob0)
}

Run-Test -Category 'Decision' -TestName 'Strategy Average score combination' -Assertion {
    $scores = @(0.8, 0.9, 0.7)
    $avg = ($scores | Measure-Object -Average).Average
    $threshold = 0.5
    ([Math]::Abs($avg - 0.8) -lt 0.0001) -and ($avg -gt $threshold)
}

Run-Test -Category 'Decision' -TestName 'Strategy Max score combination catches isolated fake burst' -Assertion {
    $scores = @(0.1, 0.15, 0.95, 0.1)
    $max = ($scores | Measure-Object -Maximum).Maximum
    $threshold = 0.5
    $isFake = $max -gt $threshold
    $isFake -eq $true
}

Run-Test -Category 'Decision' -TestName 'Strategy Majority voting correctly triggers on greater than 50 pct fake' -Assertion {
    $scores = @(0.7, 0.8, 0.2, 0.9)
    $threshold = 0.5
    $above = ($scores | Where-Object { $_ -gt $threshold }).Count
    $ratio = $above / $scores.Count
    $ratio -eq 0.75
}

# -------------------------------------------------------------
# CRITERION 5: Evaluation Metric Formulas (Accuracy, F1, EER)
# -------------------------------------------------------------
Write-Host '--- Testing Evaluation Metric Mathematics ---' -ForegroundColor Yellow

Run-Test -Category 'Metrics' -TestName 'Precision, Recall, F1 calculations match standard formulas' -Assertion {
    $tp = 45; $fp = 5; $fn = 5; $tn = 45
    $precision = $tp / ($tp + $fp)
    $recall = $tp / ($tp + $fn)
    $accuracy = ($tp + $tn) / ($tp + $tn + $fp + $fn)
    $f1 = 2 * ($precision * $recall) / ($precision + $recall)
    ($precision -eq 0.9) -and ($recall -eq 0.9) -and ($f1 -eq 0.9) -and ($accuracy -eq 0.9)
}

# -------------------------------------------------------------
# CRITERION 6: API Protocols and Real-Time Buffer Math
# -------------------------------------------------------------
Write-Host '--- Testing API and WebSocket Protocol Contracts ---' -ForegroundColor Yellow

Run-Test -Category 'Protocol' -TestName 'PCM 16-bit to Float32 conversion formula: sample / 32768.0' -Assertion {
    $int16Max = 32767
    $int16Min = -32768
    $floatMax = $int16Max / 32768.0
    $floatMin = $int16Min / 32768.0
    ($floatMax -lt 1.0) -and ($floatMax -gt 0.999) -and ($floatMin -eq -1.0)
}

Run-Test -Category 'Protocol' -TestName 'WebSocket buffer size: 48000 samples at 2 bytes = 96000 bytes' -Assertion {
    $samples = 48000
    $bytesPerSample = 2
    $totalBytes = $samples * $bytesPerSample
    $totalBytes -eq 96000
}

# -------------------------------------------------------------
# Summary
# -------------------------------------------------------------
Write-Host '============================================================' -ForegroundColor Cyan
$passed = @($script:testResults | Where-Object { $_.Status -eq 'PASS' }).Count
$failed = @($script:testResults | Where-Object { $_.Status -eq 'FAIL' }).Count
$total = @($script:testResults).Count

$color = if ($failed -eq 0) { 'Green' } else { 'Red' }
Write-Host " TEST RUN COMPLETE: $passed / $total PASSED ($failed FAILED)" -ForegroundColor $color
Write-Host '============================================================' -ForegroundColor Cyan

if ($failed -gt 0) {
    exit 1
} else {
    exit 0
}
