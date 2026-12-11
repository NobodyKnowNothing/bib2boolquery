// bib2boolsearch 1.0.0 - canonical tags for your seed papers.
// Query fingerprint (SHA-256 of the generic query): 70a8b9db22396ad8898a24006437d8e2cb73a98e9077eb1df0bade90c5e0929e
// Zotero 7: Tools > Developer > Run JavaScript, tick 'Run as async function', paste, Run.
// Items are matched by DOI, then by exact title, in your personal library.
const ASSIGNMENTS = [
  {"key":"muller2021deep","doi":"10.1000/xyz.2021.001","title":"Deep Learning for Automated Citation Screening in Systematic Reviews","tags":["systematic reviews","citation screening"]},
  {"key":"garcia2022active","doi":"","title":"Active Learning to Prioritise Citation Screening","tags":["systematic reviews","citation screening","technology assisted review"]},
  {"key":"chen2023llm","doi":"","title":"Large Language Models as Zero-Shot Citation Screeners","tags":["systematic reviews","citation screening"]},
  {"key":"okafor2024tar","doi":"","title":"Stopping Rules for Technology Assisted Review","tags":["systematic reviews","citation screening","technology assisted review"]},
];
const libraryID = Zotero.Libraries.userLibraryID;
let tagged = 0;
const missing = [];
for (const a of ASSIGNMENTS) {
  let ids = [];
  if (a.doi) {
    const s = new Zotero.Search();
    s.libraryID = libraryID;
    s.addCondition('DOI', 'is', a.doi);
    ids = await s.search();
  }
  if (!ids.length && a.title) {
    const s = new Zotero.Search();
    s.libraryID = libraryID;
    s.addCondition('title', 'is', a.title);
    ids = await s.search();
  }
  if (!ids.length) { missing.push(a.key); continue; }
  for (const id of ids) {
    const item = await Zotero.Items.getAsync(id);
    for (const t of a.tags) item.addTag(t);
    await item.saveTx();
    tagged++;
  }
}
return `Tagged ${tagged} item(s); not found: ${missing.length ? missing.join(', ') : 'none'}`;
