// The complete reader table remains available without JavaScript.
for (const catalog of document.querySelectorAll(".reader-catalog")) {
    const filter = catalog.querySelector(".reader-filter");
    const query = filter.querySelector("input");
    const status = filter.querySelector("output");
    const rows = [...catalog.querySelectorAll("tbody tr")];

    function filterReaders() {
        const words = query.value.toLowerCase().trim().split(/\s+/);
        let matches = 0;
        for (const row of rows) {
            const text = row.textContent.toLowerCase();
            row.hidden = !words.every(word => text.includes(word));
            if (!row.hidden) matches++;
        }
        status.textContent = matches
            ? `${matches} of ${rows.length} readers`
            : "No match. Try a shorter filename or vendor name.";
    }

    filter.hidden = false;
    query.addEventListener("input", filterReaders);
    filterReaders();
}
