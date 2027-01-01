<#
.SYNOPSIS
Run phy's tests (pytest) on a Windows desktop that is never shown, with a log, a timeout and a check
for dialogs that wait for a person.

.DESCRIPTION
Runs pytest from the repository root (the folder above this script, so it also works from a git
worktree and from any current directory) on a Win32 desktop of its own ("phy_tests", created with
CreateDesktop and never shown). Whatever window the tests open, and the windows of every child
process, is drawn there and never comes over your windows or takes the focus. -Visible runs on your
desktop instead, to watch.

phy/conftest.py sets QT_QPA_PLATFORM=offscreen unless it is already set, so the tests normally open no
window at all; the hidden desktop also covers a native window or dialog that a test opens anyway. With
-Visible the script sets QT_QPA_PLATFORM=windows for the run (unless you set it yourself) so the GUI
windows can be watched.

What runs mirrors the Makefile targets (see CLAUDE.md, "Commands"):
  -Target test   phy scripts/tests, without phy/apps (make test, minus lint and format-check)
  -Target apps   phy/apps/ (make test-apps)
  -Target full   phy scripts/tests, with phy/apps last (make test-full, minus lint and format-check)
Lint and format checks are not run here: use ruff (see CLAUDE.md).
Arguments that are not parameters of this script go to pytest. When one of them names an existing
file or folder (or a node id, path::test), no -Target default is added and only those tests run;
otherwise -Target (default test) names the tests. Coverage is off (--no-cov) unless -Coverage is given,
because pyproject's addopts always add --cov=phy.

Put pytest options after "--" so PowerShell does not read them as parameters of this script (-s would
match -Script, -t is ambiguous; -v would match -Visible, which this script refuses):
    tools\Run-Tests.ps1 -- -x -k merge
    tools\Run-Tests.ps1 phy/cluster/tests/test_supervisor.py -- --repeat 5
Call the script from a PowerShell session (& tools\Run-Tests.ps1 ...), not as "pwsh -File", which
reads "--" as a parameter name.

Python: -Python, else .venv\Scripts\python.exe of this repository, else "uv run --no-sync python".
(A git worktree has no .venv of its own: pass -Python <main checkout>\.venv\Scripts\python.exe.)
The environment of the calling PowerShell is passed through; PYTHONUNBUFFERED and PYTHONIOENCODING are
set (unless you set them) so the log grows line by line and reads as UTF-8.

Output: the log is written under %LOCALAPPDATA%\phy\test_logs\ (timestamped; the newest -Keep stay) and
echoed to the console while it grows. The last line is a one-line PASS/FAIL summary with the log path.

Exit codes: pytest's own (0 passed, 1 failed, 2 interrupted/usage, 5 nothing collected, ...);
  2   the script could not start the run (no Python found, bad arguments; pytest's own 2 is also possible)
  3   a native dialog (window class #32770, e.g. a message box) of the run's processes waited for a
      person on the hidden desktop for -DialogSec seconds: an ACTION NEEDED block names its title, the
      run is stopped (process tree killed) and the test must be rerun with -Visible
  124 -TimeoutMin / -TimeoutSec ran out: the process tree is killed
The process tree is also killed when this script is interrupted (Ctrl+C), so no python is left behind.

.PARAMETER Target
test (default), apps or full; see above. Ignored when pytest arguments name tests.

.PARAMETER Visible
Run on your desktop, with QT_QPA_PLATFORM=windows unless already set, so the GUI windows can be watched.
They come over your other windows and take the focus. No dialog check is made.

.PARAMETER Coverage
Keep pyproject's --cov=phy (slower). The default adds --no-cov.

.PARAMETER Python
The python.exe to use (default: .venv\Scripts\python.exe of the repository, else uv).

.PARAMETER Script
Run this Python script instead of pytest (the remaining arguments are the script's), for example a
tools\*.py generator or a probe that opens a window, so that it too runs hidden, logged and timed.

.PARAMETER TimeoutMin
Minutes after which the run is killed (exit 124). Default 30.

.PARAMETER TimeoutSec
Seconds, instead of -TimeoutMin when given (for checking the timeout path).

.PARAMETER DialogSec
Seconds a native dialog may be open before it counts as waiting for a person. Default 10.

.PARAMETER Keep
How many logs to keep in the log folder. Default 10.

.PARAMETER LogDir
Folder for the logs (default %LOCALAPPDATA%\phy\test_logs).

.PARAMETER Desktop
Name of the hidden desktop (default phy_tests); give runs started at the same time different names.

.PARAMETER DryRun
Print the command line and run nothing.

.EXAMPLE
tools\Run-Tests.ps1
tools\Run-Tests.ps1 -Target apps
tools\Run-Tests.ps1 -Target full -Coverage
tools\Run-Tests.ps1 phy/cluster/tests/test_supervisor.py::test_task_logger_delegates_merge_follow_up
tools\Run-Tests.ps1 phy/cluster/tests -- -x -k merge --repeat 5
tools\Run-Tests.ps1 phy/gui/tests/test_widgets.py -Visible
tools\Run-Tests.ps1 -Script tools\check_docs.py
#>
[CmdletBinding()]
param(
    [ValidateSet('test', 'apps', 'full')] [string] $Target = 'test',
    [switch] $Visible,
    [switch] $Coverage,
    [string] $Python = '',
    [string] $Script = '',
    [ValidateRange(1, 1440)] [int] $TimeoutMin = 30,
    [ValidateRange(0, 86400)] [int] $TimeoutSec = 0,
    [ValidateRange(1, 3600)] [int] $DialogSec = 10,
    [ValidateRange(1, 1000)] [int] $Keep = 10,
    [string] $LogDir = '',
    [string] $Desktop = 'phy_tests',
    [switch] $DryRun,
    [Parameter(Position = 0, ValueFromRemainingArguments = $true)] [string[]] $PytestArgs = @()
)

$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)

# "-v" is a prefix of -Visible: refuse it rather than put windows on the screen by accident
if ($Visible -and $MyInvocation.Line -match '(^|\s)-v(\s|$)') {
    Write-Host 'Refusing "-v": PowerShell reads it as -Visible. Pass pytest options after "--" (... -- -v).'
    exit 2
}

# ---- python and the command line ----------------------------------------------------------------

function Find-PythonCommand {
    # the command prefix as an array: the executable and any fixed arguments
    if ($Python) {
        if (-not (Test-Path -LiteralPath $Python)) { throw "-Python not found: $Python" }
        return @((Resolve-Path -LiteralPath $Python).Path)
    }
    $venv = Join-Path $repo '.venv\Scripts\python.exe'
    if (Test-Path $venv) { return @($venv) }
    $uv = Get-Command uv -ErrorAction SilentlyContinue
    if ($uv) { return @($uv.Source, 'run', '--no-sync', 'python') }
    throw "No Python: $venv does not exist and uv is not on the PATH. Pass -Python <python.exe>."
}

function ConvertTo-CmdArg([string] $a) {
    # quote for CreateProcess (backslash rules) and for cmd.exe (metacharacters inside quotes are literal)
    if ($a -match '^[\w\-\.:/\\=,\[\]]+$') { return $a }
    $q = $a -replace '(\\*)"', '$1$1\"'
    $q = $q -replace '(\\+)$', '$1$1'
    return '"' + $q + '"'
}

try {
    $py = @(Find-PythonCommand)
} catch {
    Write-Host "FAIL: $($_.Exception.Message)"
    exit 2
}

$runArgs = @()
if ($Script) {
    if (-not (Test-Path -LiteralPath $Script)) { Write-Host "FAIL: -Script not found: $Script"; exit 2 }
    $runArgs += @((Resolve-Path -LiteralPath $Script).Path) + $PytestArgs
} else {
    $runArgs += @('-m', 'pytest')
    $named = $false
    # the value of one of these options is not a test, even when a folder has its name (-k plugins)
    $valueOptions = @('-k', '-m', '-p', '-o', '-n', '-W', '-c', '--deselect', '--ignore', '--ignore-glob', '--repeat')
    $isValue = $false
    foreach ($a in $PytestArgs) {
        if ($isValue) { $isValue = $false; continue }
        if ($a.StartsWith('-')) { $isValue = $valueOptions -ccontains $a; continue }
        # relative to the repository, where pytest runs, not to the caller's folder
        if (Test-Path -LiteralPath ([IO.Path]::Combine($repo, ($a -split '::')[0]))) { $named = $true; break }
    }
    if (-not $named) {
        switch ($Target) {
            'test' { $runArgs += @('phy', 'scripts/tests', '--ignore=phy/apps/') }
            'apps' { $runArgs += @('phy/apps/') }
            'full' { $runArgs += @('phy', 'scripts/tests') }
        }
    }
    if (-not $Coverage) { $runArgs += '--no-cov' }
    $runArgs += @('-p', 'no:cacheprovider') + $PytestArgs
}

if ($LogDir -eq '') { $LogDir = Join-Path $env:LOCALAPPDATA 'phy\test_logs' }
New-Item -ItemType Directory -Force $LogDir | Out-Null
# Milliseconds keep two runs started in the same second by one PowerShell from sharing a log.
$stamp = Get-Date -Format 'yyyyMMdd_HHmmss_fff'
$log = Join-Path $LogDir "${stamp}_$PID.log"

$command = (($py + $runArgs) | ForEach-Object { ConvertTo-CmdArg $_ }) -join ' '
# /s: only the outer quotes are stripped, whatever the command contains
$cmdLine = "cmd.exe /d /s /c `"$command > `"$log`" 2>&1`""

if ($DryRun) {
    Write-Host "cwd: $repo"
    Write-Host $cmdLine
    exit 0
}

# ---- hidden desktop -----------------------------------------------------------------------------

$source = @'
using System;
using System.Runtime.InteropServices;
using System.Text;

// A process started on a desktop that is never shown (or, with a null desktop name, on the user's):
// its windows, and those of its children, which inherit the desktop, cannot come over the user's windows
// or take the focus. Id, HasExited and ExitCode as on System.Diagnostics.Process. DialogWindows finds the
// native dialogs (class #32770: message boxes, file pickers) that given processes show on the hidden desktop.
public class PhyTestDesktop {
    [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)]
    struct STARTUPINFO {
        public int cb; public string lpReserved; public string lpDesktop; public string lpTitle;
        public int dwX, dwY, dwXSize, dwYSize, dwXCountChars, dwYCountChars, dwFillAttribute, dwFlags;
        public short wShowWindow, cbReserved2;
        public IntPtr lpReserved2, hStdInput, hStdOutput, hStdError;
    }
    [StructLayout(LayoutKind.Sequential)]
    struct PROCESS_INFORMATION { public IntPtr hProcess, hThread; public int dwProcessId, dwThreadId; }

    [DllImport("user32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
    static extern IntPtr CreateDesktop(string name, IntPtr device, IntPtr devmode, int flags, uint access, IntPtr sa);
    [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
    static extern bool CreateProcess(string app, StringBuilder cmd, IntPtr pa, IntPtr ta, bool inherit,
        uint flags, IntPtr env, string dir, ref STARTUPINFO si, out PROCESS_INFORMATION pi);
    [DllImport("kernel32.dll")] static extern uint WaitForSingleObject(IntPtr h, uint ms);
    [DllImport("kernel32.dll")] static extern bool GetExitCodeProcess(IntPtr h, out uint code);
    [DllImport("kernel32.dll")] static extern bool CloseHandle(IntPtr h);
    delegate bool EnumWindowsProc(IntPtr hwnd, IntPtr lParam);
    [DllImport("user32.dll")] static extern bool EnumDesktopWindows(IntPtr desk, EnumWindowsProc fn, IntPtr lParam);
    [DllImport("user32.dll")] static extern bool IsWindowVisible(IntPtr hwnd);
    [DllImport("user32.dll")] static extern uint GetWindowThreadProcessId(IntPtr hwnd, out uint pid);
    [DllImport("user32.dll", CharSet = CharSet.Unicode)] static extern int GetClassName(IntPtr hwnd, StringBuilder s, int n);
    [DllImport("user32.dll", CharSet = CharSet.Unicode)] static extern int GetWindowText(IntPtr hwnd, StringBuilder s, int n);

    const uint GENERIC_ALL = 0x10000000, CREATE_NEW_CONSOLE = 0x10;
    const int STARTF_USESHOWWINDOW = 1; const short SW_HIDE = 0;
    static IntPtr desktop = IntPtr.Zero;   // held open for the life of this PowerShell

    IntPtr handle;
    public int Id { get; private set; }

    public static PhyTestDesktop Start(string desktopName, string commandLine, string dir) {
        var si = new STARTUPINFO();
        si.cb = Marshal.SizeOf(typeof(STARTUPINFO));
        if (!string.IsNullOrEmpty(desktopName)) {
            if (desktop == IntPtr.Zero) {
                desktop = CreateDesktop(desktopName, IntPtr.Zero, IntPtr.Zero, 0, GENERIC_ALL, IntPtr.Zero);
                if (desktop == IntPtr.Zero) throw new System.ComponentModel.Win32Exception(Marshal.GetLastWin32Error());
            }
            si.lpDesktop = @"WinSta0\" + desktopName;
        }
        si.dwFlags = STARTF_USESHOWWINDOW; si.wShowWindow = SW_HIDE;
        PROCESS_INFORMATION pi;
        if (!CreateProcess(null, new StringBuilder(commandLine), IntPtr.Zero, IntPtr.Zero, false,
                CREATE_NEW_CONSOLE, IntPtr.Zero, dir, ref si, out pi))
            throw new System.ComponentModel.Win32Exception(Marshal.GetLastWin32Error());
        CloseHandle(pi.hThread);
        var p = new PhyTestDesktop();
        p.handle = pi.hProcess; p.Id = pi.dwProcessId;
        return p;
    }
    public bool HasExited { get { return WaitForSingleObject(handle, 0) == 0; } }
    public int ExitCode { get { uint c; GetExitCodeProcess(handle, out c); return unchecked((int)c); } }

    // the titles of the visible native dialogs of processes PIDS on the hidden desktop
    public static string[] DialogWindows(int[] pids) {
        var found = new System.Collections.Generic.List<string>();
        if (desktop == IntPtr.Zero) return found.ToArray();
        var want = new System.Collections.Generic.HashSet<int>(pids);
        EnumDesktopWindows(desktop, (hwnd, l) => {
            uint pid; GetWindowThreadProcessId(hwnd, out pid);
            if (!want.Contains((int)pid) || !IsWindowVisible(hwnd)) return true;
            var cls = new StringBuilder(64); GetClassName(hwnd, cls, cls.Capacity);
            if (cls.ToString() != "#32770") return true;
            var title = new StringBuilder(256); GetWindowText(hwnd, title, title.Capacity);
            found.Add(title.ToString());
            return true;
        }, IntPtr.Zero);
        return found.ToArray();
    }
}
'@
if (-not ('PhyTestDesktop' -as [type])) { Add-Type -TypeDefinition $source -Language CSharp }

function Get-ProcessTree($rootId) {
    # the ids of process ROOTID and all its descendants, parents first
    $all = @(Get-CimInstance Win32_Process -Property ProcessId, ParentProcessId -ErrorAction SilentlyContinue)
    $ids = @([int]$rootId); $i = 0
    while ($i -lt $ids.Count) {
        foreach ($p in $all) { if ($p.ParentProcessId -eq $ids[$i] -and $ids -notcontains [int]$p.ProcessId) { $ids += [int]$p.ProcessId } }
        $i++
    }
    return [int[]]$ids
}

function Stop-ProcessTree($rootId) {
    $ids = Get-ProcessTree $rootId
    [array]::Reverse($ids)   # children first, so none is left behind when its parent goes
    foreach ($id in $ids) { Stop-Process -Id $id -Force -ErrorAction SilentlyContinue }
}

function Show-ActionNeeded([string] $title) {
    $rerun = 'tools\Run-Tests.ps1'
    if ($Script) { $rerun += " -Script `"$Script`"" } else { $rerun += " -Target $Target" }
    if ($PytestArgs.Count -gt 0) { $rerun += ' -- ' + ($PytestArgs -join ' ') }
    $bar = '!' * 100
    Write-Host ''
    Write-Host $bar -ForegroundColor Yellow
    Write-Host '!!  ACTION NEEDED: a test is waiting for an answer from a person' -ForegroundColor Yellow
    Write-Host "!!  window:  `"$title`" (a native dialog)" -ForegroundColor Yellow
    Write-Host '!!  Nobody can answer it on the hidden desktop, so this run is stopped (exit 3).' -ForegroundColor Yellow
    Write-Host '!!  Rerun just that test on your desktop and answer the window:' -ForegroundColor Yellow
    Write-Host "!!    $rerun -Visible" -ForegroundColor Yellow
    Write-Host $bar -ForegroundColor Yellow
}

# ---- environment ---------------------------------------------------------------------------------

# the run inherits this PowerShell's environment, set below and restored when the run is over
$savedEnv = @{}
foreach ($name in 'PYTHONUNBUFFERED', 'PYTHONIOENCODING', 'QT_QPA_PLATFORM') {
    $savedEnv[$name] = [Environment]::GetEnvironmentVariable($name)
}

# ---- run ----------------------------------------------------------------------------------------

$timeoutSeconds = $TimeoutMin * 60
if ($TimeoutSec -gt 0) { $timeoutSeconds = $TimeoutSec }
$where = "hidden desktop $Desktop"
if ($Visible) { $where = 'your desktop (-Visible)' }
Write-Host "phy tests on $where"
Write-Host "cwd: $repo"
Write-Host "cmd: $command"
Write-Host "log: $log"

$decoder = [Text.Encoding]::UTF8.GetDecoder()
$offset = 0L
function Read-NewText {
    if (-not (Test-Path $log)) { return '' }
    $fs = [IO.File]::Open($log, [IO.FileMode]::Open, [IO.FileAccess]::Read, [IO.FileShare]::ReadWrite)
    try {
        if ($fs.Length -le $script:offset) { return '' }
        [void] $fs.Seek($script:offset, [IO.SeekOrigin]::Begin)
        $buf = New-Object byte[] ($fs.Length - $script:offset)
        $n = $fs.Read($buf, 0, $buf.Length)
        $script:offset += $n
        $chars = New-Object char[] ($decoder.GetCharCount($buf, 0, $n))
        [void] $decoder.GetChars($buf, 0, $n, $chars, 0)
        return -join $chars
    } finally { $fs.Dispose() }
}

$started = Get-Date
$proc = $null
$code = $null
$dialogSince = @{}
$told = $false
$lastCheck = Get-Date
$exited = $false
try {
    # these two make the log live and UTF-8
    if (-not $env:PYTHONUNBUFFERED) { $env:PYTHONUNBUFFERED = '1' }
    if (-not $env:PYTHONIOENCODING) { $env:PYTHONIOENCODING = 'utf-8' }
    if ($Visible -and -not $env:QT_QPA_PLATFORM) { $env:QT_QPA_PLATFORM = 'windows' }
    $desktopName = $Desktop
    if ($Visible) { $desktopName = '' }
    try {
        $proc = [PhyTestDesktop]::Start($desktopName, $cmdLine, $repo)
    } catch {
        Write-Host "FAIL: could not start the run: $($_.Exception.Message)"
        exit 2
    }
    while ($true) {
        $text = Read-NewText
        if ($text) { Write-Host -NoNewline $text }
        if ($proc.HasExited) { $code = $proc.ExitCode; $exited = $true; break }
        if (((Get-Date) - $started).TotalSeconds -ge $timeoutSeconds) {
            Write-Host "`nTimeout after $timeoutSeconds s: killing the process tree of $($proc.Id)."
            Stop-ProcessTree $proc.Id
            $code = 124
            break
        }
        if (-not $Visible -and ((Get-Date) - $lastCheck).TotalSeconds -ge 1.5) {
            $lastCheck = Get-Date
            $titles = @([PhyTestDesktop]::DialogWindows((Get-ProcessTree $proc.Id)))
            foreach ($k in @($dialogSince.Keys)) { if ($titles -notcontains $k) { $dialogSince.Remove($k) } }
            foreach ($t in $titles) {
                if (-not $dialogSince.ContainsKey($t)) { $dialogSince[$t] = Get-Date; continue }
                if (((Get-Date) - $dialogSince[$t]).TotalSeconds -ge $DialogSec) {
                    $text = Read-NewText
                    if ($text) { Write-Host -NoNewline $text }
                    Show-ActionNeeded $t
                    Stop-ProcessTree $proc.Id
                    $code = 3
                    $told = $true
                    break
                }
            }
            if ($told) { break }
        }
        Start-Sleep -Milliseconds 300
    }
} finally {
    # Ctrl+C or any error: never leave the run (python and its children) behind
    if ($proc -and -not $exited -and -not $proc.HasExited) { Stop-ProcessTree $proc.Id }
    # the script runs in the caller's session: later commands must not inherit these
    foreach ($name in $savedEnv.Keys) {
        if ($null -eq $savedEnv[$name]) { Remove-Item "env:$name" -ErrorAction SilentlyContinue }
        else { Set-Item "env:$name" $savedEnv[$name] }
    }
}
Start-Sleep -Milliseconds 200
$text = Read-NewText
if ($text) { Write-Host -NoNewline $text }

# keep the newest logs of this script; -LogDir may hold the logs of others
Get-ChildItem $LogDir -Filter '*.log' -ErrorAction SilentlyContinue |
    Where-Object { $_.Name -match '^\d{8}_\d{6}_\d{3}_\d+\.log$' } | Sort-Object LastWriteTime -Descending |
    Select-Object -Skip $Keep | Remove-Item -Force -ErrorAction SilentlyContinue

# ---- summary ------------------------------------------------------------------------------------

$elapsed = [math]::Round(((Get-Date) - $started).TotalSeconds, 1)
$detail = ''
if (Test-Path $log) {
    $hit = Get-Content $log -Tail 40 -ErrorAction SilentlyContinue |
        Where-Object { $_ -match '\d+ (passed|failed|error|skipped|deselected)|no tests ran' } | Select-Object -Last 1
    if ($hit) { $detail = ' - ' + ($hit -replace '=', '').Trim() }
}
switch ($code) {
    0 { $verdict = 'PASS' }
    3 { $verdict = 'FAIL (ACTION NEEDED: a dialog waits for a person, rerun with -Visible)' }
    124 { $verdict = 'FAIL (timed out)' }
    default { $verdict = 'FAIL' }
}
Write-Host ("`n{0}: exit {1} in {2} s{3}" -f $verdict, $code, $elapsed, $detail)
Write-Host "log: $log"
exit $code
