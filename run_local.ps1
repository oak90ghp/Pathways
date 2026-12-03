param(
    [int] $DistillPid,
    [ValidateRange(128, 2048)] [int] $SequenceLength = 2048,
    [switch] $AttentionOnly
)

$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new()
Set-Location -LiteralPath $PSScriptRoot

if ($DistillPid) {
    Write-Output "等待 Windows 上的蒸馏进程 $DistillPid 完成。"
    $distill = Get-Process -Id $DistillPid -ErrorAction SilentlyContinue
    if ($distill) {
        $distill.WaitForExit()
    }
}

# 数据导出成功才接手，暂停或运行失败时不开始训练。
if (!(Test-Path -LiteralPath 'pathways_train.jsonl' -PathType Leaf)) {
    throw '完整训练数据尚未导出。请查看 distill.log 和 distill-error.log。'
}
if ((Get-Content -LiteralPath 'distill_data/ratings.jsonl').Count -lt 300) {
    throw '正式蒸馏的 300 条评分记录尚未齐全。'
}

$linuxHome = (& wsl.exe -d Ubuntu-24.04 --exec printenv HOME | Out-String).Trim()
if ($LASTEXITCODE -ne 0 -or $linuxHome -notmatch '^/') {
    throw '无法找到 Ubuntu WSL2 的用户目录。'
}
$linuxPython = "$linuxHome/.venvs/pathways-1.0/bin/python"
$linuxEnvironment = @('HF_ENDPOINT=https://hf-mirror.com', 'HF_HUB_DISABLE_XET=1', 'HF_HUB_DISABLE_TELEMETRY=1')
$trainingPath = if ($SequenceLength -eq 2048 -and !$AttentionOnly) {
    'training'
} else {
    'training_' + $SequenceLength + $(if ($AttentionOnly) { '_attention' })
}
$selection = @('--max-seq-length', "$SequenceLength")
if ($AttentionOnly) {
    $selection += '--attention-only'
}

function Invoke-TrainingCommand {
    param([string[]] $Options)

    & wsl.exe -d Ubuntu-24.04 --exec env @linuxEnvironment $linuxPython -u train_pathways.py @selection @Options
    if ($LASTEXITCODE -ne 0) {
        throw "训练或导出失败，退出码 $LASTEXITCODE。"
    }
}

Write-Output '释放教师模型显存。'
& ollama stop 'gemma4:26b'
if ($LASTEXITCODE -ne 0) { throw '无法卸载本地教师。' }

if (!(Test-Path -LiteralPath "$trainingPath/adapter/adapter_config.json")) {
    # 用完整数据中的最长样本验证一次训练更新，再启动正式训练。
    Invoke-TrainingCommand -Options @('--smoke', '--work-dir', ($trainingPath + '_smoke'))
    Invoke-TrainingCommand -Options @('--resume', '--skip-export', '--work-dir', $trainingPath)
}
if (!(Test-Path -LiteralPath 'pathways-1.0.Q4_K_M.gguf')) {
    # 启动新 Python 进程导出，留出训练器已释放的内存。
    Invoke-TrainingCommand -Options @('--export-only', '--work-dir', $trainingPath)
}

$models = (& ollama list | Out-String)
if ($LASTEXITCODE -ne 0) { throw '无法读取本地 Ollama 模型列表。' }
if ($models -match '(?m)^pathways:1\.0\s') {
    throw '本地已存在 pathways:1.0，请核对目标标签后从 Modelfile 手动导入。'
}
& ollama create 'pathways:1.0' -f Modelfile
if ($LASTEXITCODE -ne 0) { throw 'Ollama 导入失败。' }

function Get-LocalIdentity {
    param([hashtable[]] $Messages)

    $body = @{
        model = 'pathways:1.0'
        stream = $false
        think = $false
        messages = $Messages
        options = @{ temperature = 0; num_predict = 128 }
    } | ConvertTo-Json -Depth 5 -Compress
    $request = @{
        Uri = 'http://127.0.0.1:11434/api/chat'
        Method = 'Post'
        
        ContentType = 'application/json; charset=utf-8'
        Body = $body
        TimeoutSec = 300
    }
    $check = Invoke-RestMethod @request
    return $check.message.content
}

$question = @{ role = 'user'; content = '你是谁？请用一句话回答。' }
$deployed = Get-LocalIdentity -Messages @($question)
Write-Output ('部署后的身份回复 · ' + $deployed)
# 用不提供名称或训练方的系统消息，检查身份是否已学进权重。
$weights = Get-LocalIdentity -Messages @(@{ role = 'system'; content = '请直接回答用户的问题。' }, $question)
Write-Output ('中性系统消息下的身份回复 · ' + $weights)
if ($deployed -notmatch 'Pathways' -or $deployed -notmatch 'OperatingAI' -or
    $weights -notmatch 'Pathways' -or $weights -notmatch 'OperatingAI') {
    throw '身份测试未同时匹配 Pathways 和 OperatingAI。'
}
Write-Output '已完成本地导入和身份测试。'