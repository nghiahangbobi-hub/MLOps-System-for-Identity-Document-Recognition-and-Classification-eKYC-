param(
    [Parameter(Mandatory=$true)][string]$SshConfig,
    [string]$Tag = (Get-Date -Format 'yyyyMMdd-HHmmss')
)
$ErrorActionPreference = 'Stop'
if ($Tag -notmatch '^[A-Za-z0-9_.-]+$') { throw 'Invalid image tag.' }
if (-not (Test-Path -LiteralPath $SshConfig -PathType Leaf)) { throw 'SSH config not found.' }
Set-Location (Resolve-Path (Join-Path $PSScriptRoot '../..'))
if ((az account show --query id -o tsv) -ne '828ac4b5-58f7-4b8d-a8a8-f37b6e10d7a0') { throw 'Wrong Azure subscription.' }
$image = "f8686f66f2734c588ed93e4584f277cf.azurecr.io/ekyc-full:$Tag"
docker build --target azure -t $image .
if ($LASTEXITCODE -ne 0) { throw 'Build failed.' }
Get-Content -Raw tests/smoke_cloud.py | docker run --rm -i --network none $image python -
if ($LASTEXITCODE -ne 0) { throw 'Cloud regression checks failed.' }
az acr login -n f8686f66f2734c588ed93e4584f277cf --only-show-errors -o none
if ($LASTEXITCODE -ne 0) { throw 'Registry login failed.' }
docker push $image
if ($LASTEXITCODE -ne 0) { throw 'Image push failed.' }
scp -F $SshConfig azure/full/update-image.sh 'ekyc-full-demo:update-image.sh'
if ($LASTEXITCODE -ne 0) { throw 'Update script upload failed.' }
ssh -F $SshConfig ekyc-full-demo "sudo bash /home/ekycadmin/update-image.sh $image"
if ($LASTEXITCODE -ne 0) { throw 'VM application update failed.' }
