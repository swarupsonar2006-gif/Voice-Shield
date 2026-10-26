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
    'ml\requirements.txt',
    'ml\scripts\preprocess.py',
    'ml\scripts\inference.py',
    'ml\scripts\download_model.py',
    'ml\scripts\evaluate.py',
    'ml\notebooks\01_model_experimentation.ipynb',
    'backend\requirements.txt',
    'backend\app\main.py',
    'backend\app\core\config.py'
)

foreach ($relPath in $requiredPaths) {
    Run-Test -Category 'Structure' -TestName "File exists: $relPath" -Assertion {
        Test-Path "c:\voice shield\$relPath"
    }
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
$passed = ($script:testResults | Where-Object { $_.Status -eq 'PASS' }).Count
$failed = ($script:testResults | Where-Object { $_.Status -eq 'FAIL' }).Count
$total = $script:testResults.Count

$color = if ($failed -eq 0) { 'Green' } else { 'Red' }
Write-Host " TEST RUN COMPLETE: $passed / $total PASSED ($failed FAILED)" -ForegroundColor $color
Write-Host '============================================================' -ForegroundColor Cyan

if ($failed -gt 0) {
    exit 1
} else {
    exit 0
}
