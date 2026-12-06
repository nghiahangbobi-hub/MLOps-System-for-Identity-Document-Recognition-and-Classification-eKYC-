param([string]$Tag = (Get-Date -Format 'yyyyMMdd-HHmmss'), [switch]$PredictionOnly)
$ErrorActionPreference = 'Stop'
if (-not $PredictionOnly) {
    throw 'URL hiện chuyển tiếp tới bản đầy đủ. Dùng azure/full/update.ps1; thêm -PredictionOnly chỉ khi muốn quay lại bản chỉ dự đoán.'
}
Set-Location (Resolve-Path (Join-Path $PSScriptRoot '..'))
$registry = 'f8686f66f2734c588ed93e4584f277cf'
$image = "$registry.azurecr.io/ekyc-web:$Tag"
$subscription = az account show --query id -o tsv
if ($LASTEXITCODE -ne 0 -or $subscription -ne '828ac4b5-58f7-4b8d-a8a8-f37b6e10d7a0') {
    throw 'Chọn đúng subscription Azure for Students trước khi cập nhật.'
}
docker build -f azure/Dockerfile.web -t $image .
if ($LASTEXITCODE -ne 0) { throw 'Docker build thất bại.' }
az acr login -n $registry
if ($LASTEXITCODE -ne 0) { throw 'Đăng nhập registry thất bại.' }
docker push $image
if ($LASTEXITCODE -ne 0) { throw 'Docker push thất bại.' }
az containerapp update -g rg-ekyc-demo -n ekyc-web-demo --image $image --query '{name:name,status:properties.provisioningState,url:properties.configuration.ingress.fqdn}' -o json
if ($LASTEXITCODE -ne 0) { throw 'Cập nhật Container App thất bại.' }
