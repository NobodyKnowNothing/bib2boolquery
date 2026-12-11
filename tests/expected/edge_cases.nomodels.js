// bib2boolsearch 1.0.0 - canonical tags for your seed papers.
// Query fingerprint (SHA-256 of the generic query): 6b5e9a2c9e099015f443018eeb7aff223ca63e1f58a1e6edbd10382343357afe
// Zotero 7: Tools > Developer > Run JavaScript, tick 'Run as async function', paste, Run.
// Items are matched by DOI, then by exact title, in your personal library.
const ASSIGNMENTS = [
  {"key":"muller2021deep","doi":"10.1000/xyz.2021.001","title":"Deep Learning for Automated Citation Screening in Systematic Reviews","tags":["systematic reviews"]},
  {"key":"garcia2022active","doi":"","title":"Active Learning to Prioritise Citation Screening","tags":["systematic reviews","active learning"]},
  {"key":"chen2023llm","doi":"","title":"Large Language Models as Zero-Shot Citation Screeners","tags":["systematic reviews","active learning"]},
  {"key":"okafor2024tar","doi":"","title":"Stopping Rules for Technology Assisted Review","tags":["systematic reviews","active learning"]},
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
