// bib2boolsearch 1.0.0 - canonical tags for your seed papers.
// Query fingerprint (SHA-256 of the generic query): b00e2318a835c39d3e3961aef8c906906e20c258d72bc9e7bd33002979fc09e8
// Zotero 7: Tools > Developer > Run JavaScript, tick 'Run as async function', paste, Run.
// Items are matched by DOI, then by exact title, in your personal library.
const ASSIGNMENTS = [
  {"key":"khraisha2023can","doi":"","title":"Can large language models replace humans in the systematic review process? Evaluating GPT-4's efficacy in screening and extracting data from peer-reviewed and grey literature in multiple languages","tags":["automated systematic review","large language models","screening"]},
  {"key":"chen2025large","doi":"","title":"Large language models streamline automated systematic review: A preliminary study","tags":["automated systematic review","large language models","screening"]},
  {"key":"sanghera2024highperformance","doi":"","title":"High-performance automated abstract screening with large language model ensembles","tags":["automated systematic review","large language models","screening"]},
  {"key":"huotala2024the","doi":"","title":"The Promise and Challenges of Using LLMs to Accelerate the Screening Process of Systematic Reviews","tags":["automated systematic review","large language models","screening"]},
  {"key":"mao2025aireview","doi":"","title":"AiReview: An Open Platform for Accelerating Systematic Reviews with LLMs","tags":["automated systematic review","large language models","screening"]},
  {"key":"liu2025leveraging","doi":"","title":"Leveraging LLMs for Title and Abstract Screening for Systematic Review: A Cost-Effective Dynamic Few-Shot Learning Approach","tags":["automated systematic review","large language models","screening"]},
  {"key":"wang2024zeroshot","doi":"","title":"Zero-shot Generative Large Language Models for Systematic Review Screening Automation","tags":["automated systematic review","large language models","screening"]},
  {"key":"scherbakov2024the","doi":"","title":"The emergence of Large Language Models (LLM) as a tool in literature reviews: an LLM automated systematic review","tags":["automated systematic review","large language models","screening"]},
  {"key":"huotala2025sesreval","doi":"","title":"SESR-Eval: Dataset for Evaluating LLMs in the Title-Abstract Screening of Systematic Reviews","tags":["automated systematic review","large language models","screening"]},
  {"key":"robinson2023biosieve","doi":"","title":"Bio-SIEVE: Exploring Instruction Tuning Large Language Models for Systematic Review Automation","tags":["automated systematic review","large language models","screening"]},
  {"key":"huotala2025aisysrev","doi":"","title":"AISysRev – LLM-based Tool for Title-abstract Screening","tags":["automated systematic review","large language models","screening"]},
  {"key":"kumar2026a","doi":"","title":"A Benchmark Framework for Screening Automation in Systematic Reviews","tags":["automated systematic review","large language models","screening"]},
  {"key":"shailendra2026lprisma","doi":"","title":"L-PRISMA: An Extension of PRISMA in the Era of Generative Artificial Intelligence (GenAI)","tags":["automated systematic review","large language models","screening"]},
  {"key":"yamoah2026finetuning","doi":"","title":"Fine-Tuning A Large Language Model for Systematic Review Screening","tags":["automated systematic review","large language models","screening"]},
  {"key":"wang2024accelerating","doi":"","title":"Accelerating Clinical Evidence Synthesis with Large Language Models","tags":["automated systematic review","large language models","screening"]},
  {"key":"wang2022neural","doi":"","title":"Neural Rankers for Effective Screening Prioritisation in Medical Systematic Review Literature Search","tags":["automated systematic review","screening"]},
  {"key":"huotala2026has","doi":"","title":"Has LLM Screening Performance Stalled in Software Engineering Systematic Reviews?","tags":["automated systematic review","large language models","screening"]},
  {"key":"zabaleta2026scilitbench","doi":"","title":"SciLitBench: Benchmark and Design Principles for LLM-Powered Systematic Literature Reviews","tags":["automated systematic review","large language models","screening"]},
  {"key":"trad2024streamlining","doi":"","title":"Streamlining Systematic Reviews: A Novel Application of Large Language Models","tags":["automated systematic review","large language models","screening"]},
  {"key":"mäntylä2026understanding","doi":"","title":"Understanding LLMs in Title-Abstract Screening: From Disagreements to Recommendations","tags":["automated systematic review","large language models","screening"]},
  {"key":"agarwal2026carf","doi":"","title":"CARF: Context-Aware Reasoning Supervision for Scientific Evidence Screening","tags":["automated systematic review","screening"]},
  {"key":"godhwani2025llmassisted","doi":"","title":"LLM-Assisted Abstract Screening with OLIVER: Evaluating Calibration and Single-Model vs. Actor-Critic Configurations in Literature Reviews","tags":["automated systematic review","large language models","screening"]},
  {"key":"rouzrokh2025lattereview","doi":"","title":"LatteReview: A Multi-Agent Framework for Systematic Review Automation Using Large Language Models","tags":["automated systematic review","large language models","screening"]},
  {"key":"schroeder2025aiassisted","doi":"","title":"AI-Assisted Data Extraction for Systematic Reviews in Education","tags":["automated systematic review","large language models"]},
  {"key":"rahgozar2026auxiliary","doi":"","title":"Auxiliary uncertainty signals for LLM-assisted systematic review screening: a benchmark across eight Cohen drug-class reviews","tags":["automated systematic review","large language models","screening"]},
  {"key":"martinelli2026nothing","doi":"","title":"Nothing Left Behind: Embedding Retrieval and Language Model Screening for High Recall Evidence Search","tags":["automated systematic review","screening"]},
  {"key":"madeyski2025llm4screenlit","doi":"","title":"LLM4SCREENLIT: Recommendations on assessing the performance of large language models for screening literature in systematic reviews","tags":["automated systematic review","large language models","screening"]},
  {"key":"guo2024large","doi":"","title":"Large Language Model for Mental Health: A Systematic Review","tags":["automated systematic review","large language models","screening"]},
  {"key":"gao2023automatic","doi":"","title":"Automatic assessment of text-based responses in post-secondary education: A systematic review","tags":["automated systematic review","large language models","screening"]},
  {"key":"barros2026on","doi":"","title":"On the Use of a Large Language Model to Support the Conduction of a Systematic Mapping Study: A Brief Report from a Practitioner's View","tags":["automated systematic review","large language models","screening"]},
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
