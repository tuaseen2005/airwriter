# Creates "Air Writer" shortcuts on the Desktop and in the Start menu, pointing at AirWriter.exe
# in this folder. Run it again after moving the folder.
$exe = Join-Path $PSScriptRoot "AirWriter.exe"
if (-not (Test-Path $exe)) { Write-Host "AirWriter.exe not found next to this script."; exit 1 }
$shell = New-Object -ComObject WScript.Shell
$places = @([Environment]::GetFolderPath("Desktop"), (Join-Path ([Environment]::GetFolderPath("Programs")) ""))
foreach ($dir in $places) {
    $lnk = $shell.CreateShortcut((Join-Path $dir "Air Writer.lnk"))
    $lnk.TargetPath = $exe
    $lnk.WorkingDirectory = $PSScriptRoot
    $lnk.IconLocation = "$exe,0"
    $lnk.Description = "Air Writer - write in the air with your finger"
    $lnk.Save()
    Write-Host "Created: $(Join-Path $dir 'Air Writer.lnk')"
}
