[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$LlamaServer,
    [Parameter(Mandatory)][string]$LlamaModel,
    [string]$DoryServer = './target/release/dory-rs.exe',
    [string]$DoryModel = './weights',
    [string]$LogDirectory = './benchmark-local',
    [int]$Port = 19084,
    [ValidateRange(1, 20)][int]$Repeats = 3
)

$ErrorActionPreference = 'Stop'
$url = "http://127.0.0.1:$Port"
$logs = (New-Item -ItemType Directory -Force $LogDirectory).FullName
$notes = foreach ($section in 1..76) {
    "Section ${section}: Inspect the sample, label the container, and record the result in the log before returning it to storage."
}
$first = @(
    @{ role = 'system'; content = 'Follow the instructions in each user turn.' }
    @{ role = 'user'; content = "Keep the following notes for later. For now, reply with only OK.`n$($notes -join "`n")`nReply with only OK." }
)
$followUp = @{
    role = 'user'
    content = 'Write the integers from 1 to 100, separated by commas. Give only the list, with no explanation.'
}

function Send-Json([string]$Path, [hashtable]$Body) {
    Invoke-RestMethod "$url$Path" -Method Post -ContentType 'application/json' `
        -Body ($Body | ConvertTo-Json -Depth 8 -Compress) -TimeoutSec 180
}

function Convert-ChatToPrompt($Messages) {
    $turns = foreach ($message in $Messages) {
        $prefix = if ($message.role -eq 'assistant') { '<think></think>' } else { '' }
        "<|im_start|>$($message.role)`n$prefix$($message.content)<|im_end|>`n"
    }
    ($turns -join '') + "<|im_start|>assistant`n<think></think>"
}

function Measure-Chat([string]$Engine, $Messages, [int]$Limit, [bool]$Cache) {
    if ($Engine -eq 'llama.cpp') {
        $tokens = (Send-Json '/tokenize' @{
            content = Convert-ChatToPrompt $Messages
            add_special = $false
            parse_special = $true
        }).tokens
        $path = '/completion'
        $body = @{ prompt = @($tokens); n_predict = $Limit; temperature = 0; cache_prompt = $Cache }
    } else {
        $path = '/v1/chat/completions'
        $body = @{ model = 'dory2'; messages = @($Messages); loops = 2; max_tokens = $Limit; cache_prompt = $Cache }
    }
    $timer = [Diagnostics.Stopwatch]::StartNew()
    $reply = Send-Json $path $body
    $timer.Stop()
    $timings = $reply.timings
    if ($Engine -eq 'llama.cpp') {
        $elapsed = $timings.predicted_ms / 1000
        $generated = $timings.predicted_n
        $prompt = $tokens.Count
        $cached = $timings.cache_n
        $prefill = $timings.prompt_ms / 1000
        if ($timings.prompt_n + $cached -ne $prompt) { throw 'llama.cpp prompt accounting differs from the submitted tokens.' }
        $answer = $reply.content
    } else {
        $elapsed = $timings.decode_seconds
        $generated = $timings.completion_tokens
        $prompt = $timings.prompt_tokens
        $cached = $reply.usage.prompt_tokens_details.cached_tokens
        $prefill = $timings.prefill_seconds
        $answer = $reply.choices[0].message.content
    }
    [pscustomobject]@{
        engine = $Engine
        mode = if ($Cache) { 'warm' } else { 'cold' }
        prompt_tokens = $prompt
        cached_prompt_tokens = $cached
        completion_tokens = $generated
        prefill_seconds = $prefill
        decode_tokens_per_second = $(if ($generated -gt 1) { ($generated - 1) / $elapsed })
        request_seconds = $timer.Elapsed.TotalSeconds
        text = $answer
    }
}

function Measure-Server([string]$Engine, [string]$Binary, [string[]]$ServerArguments) {
    $stderr = Join-Path $logs "$Engine.err.log"
    $server = Start-Process -FilePath $Binary -ArgumentList $ServerArguments -WindowStyle Hidden `
        -PassThru -RedirectStandardOutput (Join-Path $logs "$Engine.out.log") -RedirectStandardError $stderr
    try {
        $deadline = [DateTime]::UtcNow.AddMinutes(5)
        do {
            $server.Refresh()
            if ($server.HasExited -or [DateTime]::UtcNow -gt $deadline) {
                throw "Server failed to start. $(Get-Content -LiteralPath $stderr -Tail 15 | Out-String)"
            }
            try {
                if ((Invoke-RestMethod "$url/health" -TimeoutSec 3).status -eq 'ok') { break }
            } catch { }
            Start-Sleep -Milliseconds 500
        } while ($true)

        for ($run = 0; $run -le $Repeats; $run++) {
            $seed = Measure-Chat $Engine $first 1 $true
            if ($seed.text -cne 'OK') { throw "$Engine seed returned '$($seed.text)' instead of OK." }
            $history = $first + @{ role = 'assistant'; content = $seed.text } + $followUp
            $warm = Measure-Chat $Engine $history 32 $true
            $cold = Measure-Chat $Engine $history 32 $false
            if ($warm.text -cne $cold.text -or $warm.completion_tokens -ne 32 -or $cold.completion_tokens -ne 32) {
                throw "$Engine warm and cold requests must produce the same 32-token reply."
            }
            if ($warm.cached_prompt_tokens -le 0 -or $cold.cached_prompt_tokens -ne 0) {
                throw "$Engine did not report the expected prefix reuse."
            }
            if ($run -gt 0) { $cold; $warm }
        }
    } finally {
        if (!$server.HasExited) {
            Stop-Process -Id $server.Id
            $server.WaitForExit()
        }
    }
}

$dory = Measure-Server 'dory-rs' (Resolve-Path $DoryServer).Path @(
    'serve', ('"' + (Resolve-Path $DoryModel).Path + '"'), 'cuda', "$Port"
)
$llama = Measure-Server 'llama.cpp' (Resolve-Path $LlamaServer).Path @(
    '-m', ('"' + (Resolve-Path $LlamaModel).Path + '"'),
    '--host', '127.0.0.1', '--port', "$Port", '-c', '4096', '-np', '1', '-ngl', '999',
    '-fa', 'on', '--no-webui', '--cache-ram', '0',
    '--override-kv', 'dory2.num_loops=int:2,dory2.recurrent_kv_cache_mode=str:per_loop'
)
if ($dory[0].prompt_tokens -ne $llama[0].prompt_tokens -or $dory[0].text -cne $llama[0].text) {
    throw 'The engines returned different prompt counts or completion text.'
}
$dory + $llama | ConvertTo-Json -Depth 4
