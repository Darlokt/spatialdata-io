// The complete reader table remains available without JavaScript.
for (const catalog of document.querySelectorAll(".reader-catalog")) {
    const filter = catalog.querySelector(".reader-filter");
    const query = filter.querySelector("input");
    const status = filter.querySelector("output");

    // Accept Python and CLI names, and any version of a numbered file pair.
    function normalize(text) {
        return text.toLowerCase().replace(/_v\d+(?=\.)/g, "_v").replaceAll("_", "-");
    }

    const readers = Array.from(catalog.querySelectorAll("tbody tr"), row => ({
        row,
        name: normalize(row.querySelector("a").textContent.replace("Experimental", "").trim()),
        text: normalize(row.textContent),
        suffixes: Array.from(row.querySelectorAll("code"), code => code.textContent)
            .filter(value => value.startsWith("_") || value.startsWith("."))
            .map(normalize),
    }));

    function filterReaders() {
        const input = normalize(query.value.trim());
        const words = input.split(/\s+/);
        // An exact reader name such as ISS takes precedence over fragments of "tissue".
        const exact = readers.find(reader => reader.name === input);
        let matches = 0;
        for (const reader of readers) {
            reader.row.hidden = exact
                ? reader !== exact
                : !words.every(word => reader.text.includes(word) || reader.suffixes.some(s => word.endsWith(s)));
            if (!reader.row.hidden) matches++;
        }
        status.textContent = matches
            ? `${matches} of ${readers.length} readers`
            : "No match. Try a shorter filename or vendor name.";
    }

    filter.hidden = false;
    query.addEventListener("input", filterReaders);
    filterReaders();
}
