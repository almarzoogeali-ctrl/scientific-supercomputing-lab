; Per-user installer: no administrator rights needed.
#define Version "1.0.0"
[Setup]
AppId={{7B0E2D55-6C1B-4B7E-9C1E-5C5A3D1F0A42}
AppName=Scientific Supercomputing Laboratory
AppVersion={#Version}
DefaultDirName={localappdata}\Programs\SSL
DefaultGroupName=SSL
PrivilegesRequired=lowest
DisableProgramGroupPage=yes
OutputDir=..\dist
OutputBaseFilename=SSL-Setup-{#Version}
Compression=lzma2
SolidCompression=yes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
UninstallDisplayIcon={app}\SSL.exe
[Tasks]
Name: desktopicon; Description: "Create a desktop shortcut"
[Files]
Source: "..\dist\SSL\*"; DestDir: "{app}"; Flags: recursesubdirs ignoreversion
Source: "..\docs\USER_MANUAL.md"; DestDir: "{app}\docs"
Source: "..\reports\VALIDATION_REPORT.md"; DestDir: "{app}\docs"
[Icons]
Name: "{group}\Scientific Supercomputing Laboratory"; Filename: "{app}\SSL.exe"
Name: "{userdesktop}\Scientific Supercomputing Laboratory"; Filename: "{app}\SSL.exe"; Tasks: desktopicon
[Run]
Filename: "{app}\SSL.exe"; Description: "Start the program"; Flags: postinstall nowait skipifsilent
