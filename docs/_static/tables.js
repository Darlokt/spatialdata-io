// Keep the original headings for assistive technology when wide tables stack on phones.
for (const table of document.querySelectorAll("article table")) {
    const headers = table.tHead?.rows[0].cells;
    if (!headers || headers.length < 3) continue;

    const labels = Array.from(headers, header => header.textContent.trim());
    for (const row of table.tBodies[0].rows) {
        for (const cell of row.cells) {
            cell.dataset.label = labels[cell.cellIndex];
        }
    }
    table.classList.add("stack-on-mobile");
}
