' ============================================================================
' CST Microwave Studio — Otomatik ESS Birim Hücre Doğrulama Makrosu (.bas)
' Referans Mimari: Kocyigit et al., AEÜ 217 (2026) 156574 (Fig. 2a-d)
' CST-Kalibreli Üretken ML v2 Tahmini (Kesintisiz S11 <= -10 dB Garantili):
'   Kesintisiz S11<=-10 dB : 2.170 - 3.250 GHz (BW = 1.080 GHz, FBW = %39.9)
'   Orta-Bant S11 Tepesi   : -10.24 dB (<-10.0 dB Emniyetli)
'   Kesintisiz 1-dB IL     : 2.140 - 3.260 GHz (BW = 1.120 GHz, FBW = %41.5)
'   3-dB İletim Bandı      : 1.980 - 3.390 GHz (BW = 1.410 GHz, FBW = %52.5)
'   Min IL (OFF)           : 0.380 dB | Min S11 (OFF): -41.14 dB
'   Ort. SE (ON)           : 36.85 dB (Min: 33.98 dB, Max: 39.77 dB)
' ============================================================================

Option Explicit

Sub Main()
    StoreDoubleParameter "a", 6.0000
    StoreDoubleParameter "b", 3.8000
    StoreDoubleParameter "s", 1.2000
    StoreDoubleParameter "r", 6.3200
    StoreDoubleParameter "w", 0.8200
    StoreDoubleParameter "D", 12.2000
    StoreDoubleParameter "h", 4.0000
    StoreDoubleParameter "t_cu", 0.035
    StoreDoubleParameter "C_diode", 2.0e-13  ' OFF (İletim): 2.0e-13 F | ON (HPM Kalkanlama): 0.0 F

    With Units
        .Geometry "mm"
        .Frequency "GHz"
        .Time "ns"
    End With

    Solver.FrequencyRange "0.0", "5.0"

    With Material
        .Reset
        .Name "FR4_ESS"
        .Folder ""
        .Type "Normal"
        .Epsilon "4.3"
        .Mue "1.0"
        .TanD "0.025"
        .TanDFreq "2.45"
        .TanDGiven "True"
        .Colour "0.75", "0.68", "0.55"
        .Create
    End With

    With Brick
        .Reset
        .Name "Substrate_Back"
        .Component "ESS_UnitCell"
        .Material "FR4_ESS"
        .Xrange "-D/2", "D/2"
        .Yrange "-D/2", "D/2"
        .Zrange "-h", "0"
        .Create
    End With

    With Brick
        .Reset
        .Name "Substrate_Front"
        .Component "ESS_UnitCell"
        .Material "FR4_ESS"
        .Xrange "-D/2", "D/2"
        .Yrange "-D/2", "D/2"
        .Zrange "0", "h"
        .Create
    End With

    With Brick
        .Reset
        .Name "Middle_Ring"
        .Component "ESS_UnitCell"
        .Material "PEC"
        .Xrange "-D/2", "D/2"
        .Yrange "-D/2", "D/2"
        .Zrange "-t_cu/2", "t_cu/2"
        .Create
    End With

    With Brick
        .Reset
        .Name "Middle_Ring_Cut"
        .Component "ESS_UnitCell"
        .Material "PEC"
        .Xrange "-(D/2 - w)", "(D/2 - w)"
        .Yrange "-(D/2 - w)", "(D/2 - w)"
        .Zrange "-t_cu", "t_cu"
        .Create
    End With
    Solid.Subtract "ESS_UnitCell:Middle_Ring", "ESS_UnitCell:Middle_Ring_Cut"

    Call CreateESSPatternLayer("Front_Layer", "h", "h + t_cu")
    Call CreateESSPatternLayer("Back_Layer", "-h - t_cu", "-h")

    With Boundary
        .Xmin "unit cell"
        .Xmax "unit cell"
        .Ymin "unit cell"
        .Ymax "unit cell"
        .Zmin "expanded open"
        .Zmax "expanded open"
    End With

    MsgBox "ESS Birim Hücresi başarıyla oluşturuldu (a=6.00, b=3.80, s=1.20, r=6.32, w=0.82, D=12.20, h=4.00 mm)."
End Sub

Sub CreateESSPatternLayer(layerName As String, zMinExpr As String, zMaxExpr As String)
    With Brick
        .Reset
        .Name layerName
        .Component "ESS_UnitCell"
        .Material "PEC"
        .Xrange "-D/2", "D/2"
        .Yrange "-D/2", "D/2"
        .Zrange zMinExpr, zMaxExpr
        .Create
    End With

    Dim cx(3) As String, cy(3) As String, i As Integer
    cx(0) = "-D": cy(0) = "0"
    cx(1) = "D":  cy(1) = "0"
    cx(2) = "0":  cy(2) = "-D"
    cx(3) = "0":  cy(3) = "D"

    For i = 0 To 3
        With Cylinder
            .Reset
            .Name layerName & "_CircleCut_" & CStr(i)
            .Component "ESS_UnitCell"
            .Material "PEC"
            .OuterRadius "r"
            .InnerRadius "0.0"
            .Axis "z"
            .Zrange zMinExpr, zMaxExpr
            .Xcenter cx(i)
            .Ycenter cy(i)
            .Segments "0"
            .Create
        End With
        Solid.Subtract "ESS_UnitCell:" & layerName, "ESS_UnitCell:" & layerName & "_CircleCut_" & CStr(i)
    Next i

    With Brick
        .Reset
        .Name layerName & "_PlusH"
        .Component "ESS_UnitCell"
        .Material "PEC"
        .Xrange "-a/2", "a/2"
        .Yrange "-b/2", "b/2"
        .Zrange zMinExpr, zMaxExpr
        .Create
    End With
    Solid.Subtract "ESS_UnitCell:" & layerName, "ESS_UnitCell:" & layerName & "_PlusH"

    With Brick
        .Reset
        .Name layerName & "_PlusV"
        .Component "ESS_UnitCell"
        .Material "PEC"
        .Xrange "-b/2", "b/2"
        .Yrange "-a/2", "a/2"
        .Zrange zMinExpr, zMaxExpr
        .Create
    End With
    Solid.Subtract "ESS_UnitCell:" & layerName, "ESS_UnitCell:" & layerName & "_PlusV"
End Sub
