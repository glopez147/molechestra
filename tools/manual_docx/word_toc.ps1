param([string]$Docx, [string]$Pdf)
# Opens the .docx in Word, updates the table of contents (TOC) and the fields,
# saves and exports a PDF for review. Word may "disconnect" on closing; the
# files are fine anyway.
$word = New-Object -ComObject Word.Application
$word.Visible = $false
$word.DisplayAlerts = 0
try {
    $doc = $word.Documents.Open($Docx)
    $doc.Repaginate()
    foreach ($toc in $doc.TablesOfContents) { $toc.Update() }
    $doc.Fields.Update() | Out-Null
    $doc.Save()
    if ($Pdf) { $doc.ExportAsFixedFormat($Pdf, 17) }
    $pages = $doc.ComputeStatistics(2)
    Write-Output "pages: $pages  tables of contents: $($doc.TablesOfContents.Count)"
    $doc.Close()
} finally {
    try { $word.Quit() } catch {}
}
