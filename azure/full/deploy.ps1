param(
    [switch]$Apply,
    [string]$SshPublicKey,
    [string]$AdminIPv4
)
$ErrorActionPreference = 'Stop'
$subscription = '828ac4b5-58f7-4b8d-a8a8-f37b6e10d7a0'
$group = 'rg-ekyc-demo'
$scope = "/subscriptions/$subscription/resourceGroups/$group"
$registry = "$scope/providers/Microsoft.ContainerRegistry/registries/f8686f66f2734c588ed93e4584f277cf"
$workspace = "$scope/providers/Microsoft.MachineLearningServices/workspaces/aml-ekyc-demo"
$storage = "$scope/providers/Microsoft.Storage/storageAccounts/amlekycdemo2247316687"
$plan = [ordered]@{
    subscription = $subscription; group = $group; location = 'eastasia'
    vm = 'vm-ekyc-full-demo'; size = 'Standard_B2ls_v2'; memoryGiB = 4; vCPUs = 2
    osDisk = 'osdisk-ekyc-full-demo'; diskGiB = 64; diskSku = 'StandardSSD_LRS'
    vnet = 'vnet-ekyc-full-demo'; subnet = 'snet-ekyc-full-demo'
    nsg = 'nsg-ekyc-full-demo'; publicIP = 'pip-ekyc-full-demo'
    dns = 'ekyc-full-23521119.eastasia.cloudapp.azure.com'
    identity = 'id-ekyc-full-demo'
    roles = @(
        @{role='Reader';scope=$scope},
        @{role='Contributor';scope=$workspace},
        @{role='Storage Blob Data Contributor';scope=$storage},
        @{role='AcrPull';scope=$registry}
    )
    publicPorts = @(80,443,8443); ssh = 'Only supplied admin IPv4/32'
    retailVmUSDPerHour = 0.0584
}
if (-not $Apply) { $plan | ConvertTo-Json -Depth 5; return }
if (-not (Test-Path -LiteralPath $SshPublicKey -PathType Leaf)) { throw 'Supply an existing SSH public key.' }
$parsedAddress = $null
if (-not [System.Net.IPAddress]::TryParse($AdminIPv4, [ref]$parsedAddress) -or
    $parsedAddress.AddressFamily -ne [System.Net.Sockets.AddressFamily]::InterNetwork) { throw 'Supply one valid admin IPv4.' }
if ((az account show --query id -o tsv) -ne $subscription) { throw 'Wrong Azure subscription.' }
function Invoke-AzureJson {
    param([string[]]$Arguments)
    $result = & az @Arguments --only-show-errors -o json
    if ($LASTEXITCODE -ne 0) { throw ('Azure command failed: ' + ($Arguments[0..1] -join ' ')) }
    if ($result) { $result | ConvertFrom-Json }
}
$identity = Invoke-AzureJson @('identity','create','-g',$group,'-n',$plan.identity,'-l','eastasia')
foreach ($assignment in $plan.roles) {
    $existing = @(Invoke-AzureJson @('role','assignment','list','--scope',$assignment.scope)) |
        Where-Object { $_.principalId -eq $identity.principalId -and $_.roleDefinitionName -eq $assignment.role }
    if (-not $existing) {
        Invoke-AzureJson @('role','assignment','create','--assignee-object-id',$identity.principalId,
            '--assignee-principal-type','ServicePrincipal','--role',$assignment.role,'--scope',$assignment.scope) | Out-Null
    }
}
Invoke-AzureJson @('network','vnet','create','-g',$group,'-n',$plan.vnet,'-l','eastasia',
    '--address-prefixes','10.43.0.0/16','--subnet-name',$plan.subnet,'--subnet-prefixes','10.43.1.0/24') | Out-Null
Invoke-AzureJson @('network','nsg','create','-g',$group,'-n',$plan.nsg,'-l','eastasia') | Out-Null
Invoke-AzureJson @('network','nsg','rule','create','-g',$group,'--nsg-name',$plan.nsg,'-n','WebHttpsAndAcme',
    '--priority','200','--access','Allow','--protocol','Tcp','--direction','Inbound',
    '--source-address-prefixes','*','--destination-port-ranges','80','443','8443') | Out-Null
Invoke-AzureJson @('network','nsg','rule','create','-g',$group,'--nsg-name',$plan.nsg,'-n','AdminSsh',
    '--priority','210','--access','Allow','--protocol','Tcp','--direction','Inbound',
    '--source-address-prefixes',"$AdminIPv4/32",'--destination-port-ranges','22') | Out-Null
Invoke-AzureJson @('network','public-ip','create','-g',$group,'-n',$plan.publicIP,'-l','eastasia',
    '--sku','Standard','--allocation-method','Static','--dns-name','ekyc-full-23521119') | Out-Null
$existingVm = @(Invoke-AzureJson @('vm','list','-g',$group)) | Where-Object name -eq $plan.vm
if (-not $existingVm) {
    Invoke-AzureJson @('vm','create','-g',$group,'-n',$plan.vm,'-l','eastasia','--size',$plan.size,
        '--image','Ubuntu2404','--admin-username','ekycadmin','--authentication-type','ssh',
        '--ssh-key-values',$SshPublicKey,'--vnet-name',$plan.vnet,'--subnet',$plan.subnet,
        '--nsg',$plan.nsg,'--nsg-rule','NONE','--public-ip-address',$plan.publicIP,
        '--os-disk-name',$plan.osDisk,'--os-disk-size-gb','64','--storage-sku','StandardSSD_LRS',
        '--assign-identity',$identity.id,'--custom-data',(Join-Path $PSScriptRoot 'cloud-init.yaml')) | Out-Null
}
[ordered]@{vm=$plan.vm;identityClientId=$identity.clientId;identityPrincipalId=$identity.principalId;
    host=$plan.dns;publicIP=(Invoke-AzureJson @('network','public-ip','show','-g',$group,'-n',$plan.publicIP)).ipAddress} |
    ConvertTo-Json
