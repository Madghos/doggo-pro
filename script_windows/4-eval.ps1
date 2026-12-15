param(
  [Parameter(Position=0)][string]$Checkpoint='outputs/models/act-a1-obstacle-v4-ft',
  [Parameter(ValueFromRemainingArguments=$true)][string[]]$ExtraArgs
)
$ErrorActionPreference='Stop'
$Root=Split-Path -Parent $PSScriptRoot
$Python=Join-Path $Root '.venv\Scripts\python.exe'
$Path=$Checkpoint
if (-not [System.IO.Path]::IsPathRooted($Path) -and -not $Path.StartsWith('hf://') -and -not ($Path -match '^[^/]+/[^/]+$')) { $Path=Join-Path $Root $Path }
$ArgsList=@('--strategy.type=base',"--policy.path=$Path",'--robot.type=dog_sim','--task=Move the dog to the green disk','--fps=30','--robot.fps=30','--duration=20','--display_data=false','--robot.park_viewer=true','--robot.report_goal_result=true','--return_to_initial_position=false')
if (-not $PSBoundParameters.ContainsKey('Checkpoint')) {
  $ArgsList+=@('--robot.egocentric_overhead=true','--robot.goal_x=2.2','--robot.obstacle_x=1.1','--robot.obstacle_y=-0.14','--duration=30')
}
$ArgsList+=@($ExtraArgs)
Push-Location $Root
try {
  & $Python -c 'import dog_sim.robot; from lerobot.scripts.lerobot_rollout import main; main()' @ArgsList
  if ($LASTEXITCODE -ne 0) {throw "Eval failed $LASTEXITCODE"}
}
finally {Pop-Location}
