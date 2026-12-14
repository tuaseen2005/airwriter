# Uploads Air Writer to GitHub (github.com/<you>/airwriter) as one commit, laid out exactly like this
# folder, and makes GitHub Pages publish the browser version from docs/ (https://<you>.github.io/airwriter/).
#   powershell -ExecutionPolicy Bypass -File publish_github.ps1 -Message "Explain what changed"
# Every file is uploaded except what .gitignore (and .localignore, if present) lists: build output,
# your texts, the record of everything written. Files deleted here disappear from GitHub too.
# -NewHistory replaces the whole history with this one commit (old versions are no longer listed).
# Needs the GitHub command-line tool, signed in once:   G:\Tools\gh\bin\gh.exe auth login --web
param([string]$Message = "Update Air Writer", [switch]$NewHistory,
      [string]$Repo = "airwriter", [string]$Gh = "G:\Tools\gh\bin\gh.exe")
$ErrorActionPreference = "Stop"
$src = $PSScriptRoot
$tmp = Join-Path $env:TEMP "airwriter_publish"
New-Item -ItemType Directory -Force $tmp | Out-Null

function Invoke-Gh([string[]]$ghArgs) {
    $out = & $Gh @ghArgs
    if ($LASTEXITCODE -ne 0) { throw "gh $($ghArgs -join ' ') failed" }
    return $out
}
function Send-Json($path, $method, $obj) {
    $file = Join-Path $tmp "body.json"
    [IO.File]::WriteAllText($file, ($obj | ConvertTo-Json -Depth 6 -Compress), (New-Object Text.UTF8Encoding $false))
    return (Invoke-Gh @("api", "-X", $method, $path, "--input", $file)) | ConvertFrom-Json
}
function Test-Gh([string]$path) {      # true if the API path exists (a 404 is an answer, not an error)
    $old = $ErrorActionPreference; $ErrorActionPreference = "Continue"
    try { & $Gh api $path --silent 2>&1 | Out-Null; return $LASTEXITCODE -eq 0 } finally { $ErrorActionPreference = $old }
}

# --- which files: everything except the ignore rules (folder/, path/with/slash, *wildcards, plain names) ---
$rules = foreach ($name in ".gitignore", ".localignore") {
    $p = Join-Path $src $name
    if (Test-Path $p) { Get-Content $p | ForEach-Object { $_.Trim() } | Where-Object { $_ -and -not $_.StartsWith("#") } }
}
function Test-Ignored([string]$rel) {           # rel uses / separators
    $parts = $rel.Split("/")
    foreach ($r in $rules) {
        if ($r.EndsWith("/")) { if ($parts[0..($parts.Count - 2)] -contains $r.TrimEnd("/")) { return $true } }
        elseif ($r.Contains("/")) { if ($rel -like $r) { return $true } }
        elseif ($parts[-1] -like $r) { return $true }
    }
    return $false
}
$files = Get-ChildItem $src -Recurse -File -Force | ForEach-Object {
    $rel = $_.FullName.Substring($src.Length + 1).Replace("\", "/")
    if (-not (Test-Ignored $rel)) { [pscustomobject]@{ File = $_; Rel = $rel } }
} | Sort-Object Rel

# --- the repository ---
$user = (Invoke-Gh @("api", "user", "--jq", ".login")).Trim()
$full = "$user/$Repo"
$site = "https://$user.github.io/$Repo/"
if (-not (Test-Gh "repos/$full")) {
    Write-Host "creating github.com/$full"
    Send-Json "user/repos" "POST" @{ name = $Repo; auto_init = $true } | Out-Null
    Start-Sleep -Seconds 3
}
Send-Json "repos/$full" "PATCH" @{ description = "Air Writer: write in the air with your finger. A hand tracker follows your fingertip and a small neural network reads each letter. Runs in the browser and on Windows."; homepage = $site; has_wiki = $false } | Out-Null
Send-Json "repos/$full/topics" "PUT" @{ names = @("handwriting-recognition", "hand-tracking", "mediapipe", "neural-network", "pytorch", "opencv", "air-writing", "javascript", "python") } | Out-Null
$head = Send-Json "repos/$full/git/ref/heads/main" "GET" @{}

# --- upload, as one commit with exactly these files ---
$tree = @()
foreach ($f in $files) {
    $b64 = [Convert]::ToBase64String([IO.File]::ReadAllBytes($f.File.FullName))
    $blob = Send-Json "repos/$full/git/blobs" "POST" @{ content = $b64; encoding = "base64" }
    $tree += @{ path = $f.Rel; mode = "100644"; type = "blob"; sha = $blob.sha }
    Write-Host ("  {0,-44} {1,10:N0} bytes" -f $f.Rel, $f.File.Length)
}
$newTree = Send-Json "repos/$full/git/trees" "POST" @{ tree = $tree }
$body = @{ message = $Message; tree = $newTree.sha }
if (-not $NewHistory) { $body.parents = @($head.object.sha) }     # no parents: the first commit of a new history
$commit = Send-Json "repos/$full/git/commits" "POST" $body
Send-Json "repos/$full/git/refs/heads/main" "PATCH" @{ sha = $commit.sha; force = [bool]$NewHistory } | Out-Null
Write-Host "committed $($commit.sha.Substring(0,7)): $($files.Count) files$(if ($NewHistory) { ' (new history)' })"

# --- GitHub Pages: publish docs/ ---
$pages = @{ source = @{ branch = "main"; path = "/docs" } }
if (-not (Test-Gh "repos/$full/pages")) { Send-Json "repos/$full/pages" "POST" $pages | Out-Null; Write-Host "GitHub Pages switched on" }
elseif ((Send-Json "repos/$full/pages" "GET" @{}).source.path -ne "/docs") {
    Send-Json "repos/$full/pages" "PUT" $pages | Out-Null
    Send-Json "repos/$full/pages/builds" "POST" @{} | Out-Null      # rebuild from the new folder
    Write-Host "GitHub Pages now publishes docs/"
}
Write-Host "code: https://github.com/$full"
Write-Host "site: $site"
