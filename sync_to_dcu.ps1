# 一键同步本地代码到 DCU 容器
#
# 用法（在 PowerShell 里）：
#   .\sync_to_dcu.ps1 -Key "C:\path\to\private_key" -Port 22
#
# 首次使用需先修私钥权限（只做一次）：
#   icacls "C:\path\to\private_key" /inheritance:r /grant:r "$($env:USERNAME):(R)"

param(
    [Parameter(Mandatory = $true)][string]$Key,
    [string]$Remote    = "root@173.29.89.2",
    [string]$Port      = "22",
    [string]$RemoteDir = "/public/home/acyjxz1jqo/unet"
)

$ErrorActionPreference = "Stop"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$pkg  = Join-Path $env:TEMP "unet_code.tar.gz"

Write-Host "[1/3] 打包代码（排除 data/ckpt/logs）..." -ForegroundColor Cyan
Push-Location $here
try {
    tar -czf $pkg --exclude=data --exclude=ckpt --exclude=logs --exclude=report --exclude=__pycache__ --exclude=.git *
} finally {
    Pop-Location
}
$size = (Get-Item $pkg).Length / 1KB
Write-Host "      包大小: $([math]::Round($size,1)) KB" -ForegroundColor Gray

Write-Host "[2/3] 上传到 ${Remote}:$RemoteDir ..." -ForegroundColor Cyan
scp -i $Key -P $Port $pkg "${Remote}:${RemoteDir}/_code.tar.gz"
if ($LASTEXITCODE -ne 0) { throw "scp 失败，检查私钥权限和端口" }

Write-Host "[3/3] 完成。到容器里执行下面这行解压：" -ForegroundColor Green
Write-Host ""
Write-Host "  cd $RemoteDir && tar -xzf _code.tar.gz && rm -f _code.tar.gz && chown -R acyjxz1jqo:acyjxz1jqo ." -ForegroundColor Yellow
Write-Host ""
Write-Host "提示：tar 若因中文路径报错，改用 scp -r 逐个目录传。" -ForegroundColor Gray
