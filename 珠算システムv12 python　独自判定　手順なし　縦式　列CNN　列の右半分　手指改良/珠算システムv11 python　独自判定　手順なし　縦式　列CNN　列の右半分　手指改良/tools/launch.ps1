# 珠算システム（Python版）の起動・確認・削除。起動.bat / 動作確認.bat / アンインストール.bat から呼ばれます。
#
#   launch.ps1 [main.py のオプション]   起動（初回は uv・Python・部品を自動で入れる）
#   launch.ps1 offline-test             カメラなしの確認（tools\test_offline.py と tools\check_plans.py）
#   launch.ps1 uninstall                自動で入れた部品をすべて消す
#
# 前もって入れておくものはありません。入れる場所 (BASE) は %LOCALAPPDATA%\soroban_coach_v3：
#   uv\      準備ツール uv。パソコンにほかの uv（古いものなど）が入っていても、いつもこちらを使う
#   python\  Python 3.12
#   venv\    MediaPipe・OpenCV など。版は uv.lock のとおり（--frozen）なので、どのパソコンでも同じ
#   cache\   ダウンロードしたもの
# MediaPipe は日本語を含む場所から手のモデルを読めないので、ユーザー名に日本語が入っているときは
# C:\Users\Public\soroban_coach_v3 を使います。Windows の PATH などの設定は変えません。
# ARM の Windows（Snapdragon など）では、MediaPipe に ARM 用がないので、x64 の Python を使います
# （Windows のエミュレーションで動きます）。

$ErrorActionPreference = 'Stop'
$Project = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $Project
$Host.UI.RawUI.WindowTitle = Split-Path -Leaf $Project

function Get-Base {
    if ($env:SOROBAN_HOME) { return $env:SOROBAN_HOME }          # 置き場所を変えたいとき（英数字だけの場所）
    if ($env:LOCALAPPDATA -notmatch '[^\x00-\x7F]') { return Join-Path $env:LOCALAPPDATA 'soroban_coach_v3' }
    return Join-Path $env:PUBLIC 'soroban_coach_v3'
}

function Stop-WithMessage($msg) {
    Write-Host ''
    Write-Host $msg -ForegroundColor Red
    Read-Host 'Enter キーを押すと閉じます'
    exit 1
}

function Find-OwnUv {
    foreach ($p in @((Join-Path $Base 'uv\uv.exe'), (Join-Path $Base 'uv\bin\uv.exe'))) {
        if (Test-Path -LiteralPath $p) { return $p }
    }
    return $null
}

$Base = Get-Base
$mode = if ($args.Count -gt 0) { [string]$args[0] } else { '' }

# ---- アンインストール ----
if ($mode -eq 'uninstall') {
    $targets = @($Base, (Join-Path $env:LOCALAPPDATA 'soroban_coach_v3'), (Join-Path $env:PUBLIC 'soroban_coach_v3')) |
        Select-Object -Unique | Where-Object { Test-Path -LiteralPath $_ }
    if (-not $targets) { Write-Host '消すものはありません（まだ一度も起動していません）。'; Read-Host 'Enter キーを押すと閉じます'; exit 0 }
    Write-Host '次のフォルダを消します（Python・MediaPipe などの部品です。プログラム本体と記録 coach\ は消しません）:'
    $targets | ForEach-Object { Write-Host "  $_" }
    Write-Host 'ほかの版（v3〜v6 の Python 版）も同じ部品を使っているので、次に起動したときに入れ直しになります。'
    $ans = Read-Host '消してよければ y を入力して Enter'
    if ($ans -ne 'y') { Write-Host 'やめました。'; exit 0 }
    $targets | ForEach-Object { Remove-Item -LiteralPath $_ -Recurse -Force }
    Write-Host '消しました。このフォルダごと削除すれば完全に元どおりです。'
    Read-Host 'Enter キーを押すと閉じます'
    exit 0
}

# ---- オフライン版（このフォルダに offline\ があるとき）：インターネットを使わずに入れる ----
#   offline\uv\uv.exe、offline\python\cpython-3.12.*、offline\wheels\*.whl、offline\requirements.txt
#   （オフライン版の zip を作るときに入れる）。BASE に写して venv を作り、wheels から入れる。
$env:UV_PROJECT_ENVIRONMENT = Join-Path $Base 'venv'
$env:UV_PYTHON_INSTALL_DIR  = Join-Path $Base 'python'
$env:UV_CACHE_DIR           = Join-Path $Base 'cache'
$Offline = Join-Path $Project 'offline'
$useOffline = Test-Path -LiteralPath (Join-Path $Offline 'wheels')
$venvPy = Join-Path $Base 'venv\Scripts\python.exe'

if ($useOffline) {
    $env:UV_OFFLINE = '1'                                  # uv にもインターネットを使わせない
    if (-not (Find-OwnUv)) {
        New-Item -ItemType Directory -Force -Path (Join-Path $Base 'uv') | Out-Null
        Copy-Item -Path (Join-Path $Offline 'uv\*') -Destination (Join-Path $Base 'uv') -Force
    }
    $uv = Find-OwnUv
    if (-not $uv) { Stop-WithMessage 'offline\uv に uv.exe がありません。オフライン版の zip を作り直してください。' }
    $ready = $false
    if (Test-Path -LiteralPath $venvPy) {
        $ErrorActionPreference = 'Continue'
        & $venvPy -c "import mediapipe, cv2, numpy, PIL" 2>$null
        $ready = ($LASTEXITCODE -eq 0)
        $ErrorActionPreference = 'Stop'
    }
    if (-not $ready) {
        Write-Host 'Python と部品（MediaPipe、OpenCV など）を、このフォルダの offline\ から入れます。' -ForegroundColor Cyan
        Write-Host 'インターネットは使いません。1〜2 分かかります（初回だけ）...' -ForegroundColor Cyan
        $pyDir = Get-ChildItem -LiteralPath (Join-Path $Offline 'python') -Directory | Select-Object -First 1
        if (-not $pyDir) { Stop-WithMessage 'offline\python に Python がありません。オフライン版の zip を作り直してください。' }
        $pyDest = Join-Path (Join-Path $Base 'python') $pyDir.Name
        if (-not (Test-Path -LiteralPath (Join-Path $pyDest 'python.exe'))) {
            New-Item -ItemType Directory -Force -Path (Join-Path $Base 'python') | Out-Null
            Copy-Item -LiteralPath $pyDir.FullName -Destination $pyDest -Recurse -Force
        }
        $venv = Join-Path $Base 'venv'
        if (Test-Path -LiteralPath $venv) { Remove-Item -LiteralPath $venv -Recurse -Force }
        $ErrorActionPreference = 'Continue'
        & $uv venv $venv --python (Join-Path $pyDest 'python.exe')
        if ($LASTEXITCODE -eq 0) {
            & $uv pip install --python $venvPy --no-index --find-links (Join-Path $Offline 'wheels') -r (Join-Path $Offline 'requirements.txt')
        }
        $failed = ($LASTEXITCODE -ne 0) -or -not (Test-Path -LiteralPath $venvPy)
        $ErrorActionPreference = 'Stop'
        if ($failed) { Stop-WithMessage '部品を入れられませんでした。上のメッセージを見てください。' }
    }
} else {
    # ---- ふつうの版：uv を用意する（BASE\uv に入れる。PATH は変えない）----
    $uv = Find-OwnUv
    if (-not $uv) {
        Write-Host '初めての起動です。準備ツール uv を入れます（インターネットが必要です）...' -ForegroundColor Cyan
        $why = ''
        try {
            $env:UV_INSTALL_DIR = Join-Path $Base 'uv'
            $env:UV_NO_MODIFY_PATH = '1'
            [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
            Invoke-RestMethod https://astral.sh/uv/install.ps1 | Invoke-Expression
        } catch {
            $why = $_.Exception.Message
        }
        $uv = Find-OwnUv
        if (-not $uv) {
            $cmd = Get-Command uv -ErrorAction SilentlyContinue           # 入れられなかったときだけ、パソコンの uv を使う
            if ($cmd) {
                $uv = $cmd.Source
                Write-Host "uv を入れられなかったので、パソコンに入っている uv を使います: $uv" -ForegroundColor Yellow
            } else {
                Stop-WithMessage "uv を入れられませんでした。インターネットにつながっているか確かめてください。`n$why"
            }
        }
    }
    if (-not (Test-Path -LiteralPath $venvPy)) {
        Write-Host 'Python と部品（MediaPipe、OpenCV など）を入れます。数分かかります（初回だけ）...' -ForegroundColor Cyan
    }
}

# Python の指定：ふつうは 3.12。ARM の Windows では x64 の 3.12
$arch = @($env:PROCESSOR_ARCHITECTURE, $env:PROCESSOR_ARCHITEW6432)
$python = if ($arch -contains 'ARM64') { 'cpython-3.12-windows-x86_64-none' } else { '3.12' }
# uv.lock があれば、そこに書いてある版をそのまま入れる（どのパソコンでも同じ。uv.lock も書きかえない）
# 注意：$x = if (...) { @('--frozen') } と書くと、1 つだけの配列が文字列になり、@frozen が 1 文字ずつに
# 分かれて uv に渡る（uv run - で何もせずに終わる）。必ず配列のまま代入する。
$frozen = @()
if (Test-Path -LiteralPath (Join-Path $Project 'uv.lock')) { $frozen = @('--frozen') }

function Invoke-Py([object[]]$a) {
    # オフライン版は venv の Python で直接動かす（インターネットを見に行かない）。ふつうの版は uv run
    if ($useOffline) { & $venvPy @a } else { & $uv run @frozen --python $python @a }
}

# ---- 実行 ----
$ErrorActionPreference = 'Continue'
if ($mode -eq 'offline-test') {
    $code = 0
    foreach ($t in @('tools\test_offline.py', 'tools\check_plans.py')) {
        if (-not (Test-Path -LiteralPath (Join-Path $Project $t))) { continue }
        Write-Host ''
        Write-Host "確かめています: $t" -ForegroundColor Cyan
        Invoke-Py @(, $t)
        if ($LASTEXITCODE -ne 0) { $code = $LASTEXITCODE }
    }
    Write-Host ''
    if ($code -eq 0) { Write-Host '確認が終わりました。すべて OK です。結果の画像は tools\test_out\ にあります。' -ForegroundColor Green }
    else { Write-Host '確認で問題が見つかりました。上のメッセージを見てください。' -ForegroundColor Red }
    Read-Host 'Enter キーを押すと閉じます'
    exit $code
}

Invoke-Py (@('main.py') + @($args))
if ($LASTEXITCODE -ne 0) {
    Stop-WithMessage "エラーで止まりました（コード $LASTEXITCODE）。上のメッセージを見てください。`nカメラを使うほかのアプリ（TouchDesigner、Zoom など）が開いていたら閉じてから、もう一度起動してください。"
}
