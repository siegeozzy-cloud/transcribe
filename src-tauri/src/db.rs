//! Local library (SQLite): transcripts, full-text search, people and their voiceprints.

use anyhow::{Context, Result, anyhow, bail};
use rusqlite::{Connection, OptionalExtension, params};
use serde::Serialize;
use std::collections::{BTreeMap, HashSet};
use std::path::Path;
use std::sync::Mutex;

use crate::align::Segment;
use crate::voice::Known;

/// Speaker id -> display name.
pub type Names = BTreeMap<u32, String>;

/// Oldest voiceprints beyond this are dropped (keeps matching fast and adapts to voice changes).
const MAX_PRINTS_PER_PERSON: i64 = 20;

pub struct Db(Mutex<Connection>);

#[derive(Serialize, Clone, Debug)]
pub struct Summary {
    pub id: i64,
    pub title: String,
    pub file: String,
    pub duration: f64,
    pub language: String,
    pub num_speakers: u32,
    pub created_at: i64,
    pub updated_at: i64,
}

#[derive(Serialize, Clone, Debug, PartialEq)]
pub struct SpeakerLink {
    pub speaker: u32,
    pub person_id: Option<i64>,
    pub person_name: Option<String>,
    /// true = recognised automatically (user hasn't confirmed)
    pub auto: bool,
    pub score: Option<f32>,
    pub has_print: bool,
}

#[derive(Serialize, Clone, Debug)]
pub struct Stored {
    pub id: i64,
    pub title: String,
    pub file: String,
    pub duration: f64,
    pub language: String,
    pub model: String,
    pub created_at: i64,
    pub updated_at: i64,
    pub segments: Vec<Segment>,
    pub names: Names,
    pub speakers: Vec<SpeakerLink>,
    pub summary: Option<SummaryInfo>,
}

/// An AI summary (Markdown) and which model wrote it.
#[derive(Serialize, Clone, Debug, PartialEq)]
pub struct SummaryInfo {
    pub text: String,
    pub model: String,
    pub created_at: i64,
}

pub struct NewTranscript<'a> {
    pub title: &'a str,
    pub file: &'a str,
    pub duration: f64,
    pub language: &'a str,
    pub model: &'a str,
    pub segments: &'a [Segment],
    pub names: &'a Names,
}

#[derive(Serialize, Clone, Debug)]
pub struct Hit {
    pub transcript_id: i64,
    pub title: String,
    /// index into segments; -1 = title match
    pub segment: i64,
    pub start: f64,
    /// text with matches wrapped in \u{1} ... \u{2}
    pub snippet: String,
}

#[derive(Serialize, Clone, Debug)]
pub struct Person {
    pub id: i64,
    pub name: String,
    pub voiceprints: i64,
    pub transcripts: i64,
    pub created_at: i64,
}

fn now() -> i64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs() as i64)
}

fn to_blob(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn from_blob(b: &[u8]) -> Vec<f32> {
    b.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect()
}

/// Turns user input into a safe FTS5 query: every word must appear (prefix match).
fn fts_query(q: &str) -> Option<String> {
    let terms: Vec<String> = q
        .split_whitespace()
        .map(|t| t.chars().filter(|c| c.is_alphanumeric() || matches!(c, '\'' | '-')).collect::<String>())
        .filter(|t| !t.is_empty())
        .map(|t| format!("\"{}\"*", t.replace('"', "")))
        .collect();
    (!terms.is_empty()).then(|| terms.join(" "))
}

const SCHEMA_V1: &str = "
CREATE TABLE transcripts(
    id INTEGER PRIMARY KEY,
    title TEXT NOT NULL,
    file_path TEXT NOT NULL,
    duration REAL NOT NULL,
    language TEXT NOT NULL,
    model TEXT NOT NULL,
    segments TEXT NOT NULL,
    names TEXT NOT NULL DEFAULT '{}',
    created_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL
);
CREATE TABLE people(
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL UNIQUE COLLATE NOCASE,
    created_at INTEGER NOT NULL
);
CREATE TABLE voiceprints(
    id INTEGER PRIMARY KEY,
    person_id INTEGER NOT NULL REFERENCES people(id) ON DELETE CASCADE,
    transcript_id INTEGER REFERENCES transcripts(id) ON DELETE SET NULL,
    embedding BLOB NOT NULL,
    created_at INTEGER NOT NULL,
    UNIQUE(person_id, transcript_id)
);
CREATE TABLE transcript_speakers(
    transcript_id INTEGER NOT NULL REFERENCES transcripts(id) ON DELETE CASCADE,
    speaker INTEGER NOT NULL,
    embedding BLOB,
    person_id INTEGER REFERENCES people(id) ON DELETE SET NULL,
    auto INTEGER NOT NULL DEFAULT 0,
    score REAL,
    PRIMARY KEY(transcript_id, speaker)
);
CREATE VIRTUAL TABLE segments_fts USING fts5(
    text, transcript_id UNINDEXED, seg UNINDEXED, start UNINDEXED,
    tokenize = 'unicode61 remove_diacritics 2'
);
";

/// v0.3: AI summaries.
const SCHEMA_V2: &str = "
ALTER TABLE transcripts ADD COLUMN summary TEXT;
ALTER TABLE transcripts ADD COLUMN summary_model TEXT;
ALTER TABLE transcripts ADD COLUMN summary_at INTEGER;
";

impl Db {
    pub fn open(path: &Path) -> Result<Self> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let conn = Connection::open(path).with_context(|| format!("opening {}", path.display()))?;
        Self::init(conn)
    }

    #[cfg(test)]
    pub fn memory() -> Result<Self> {
        Self::init(Connection::open_in_memory()?)
    }

    fn init(conn: Connection) -> Result<Self> {
        conn.pragma_update(None, "foreign_keys", "ON")?;
        conn.pragma_update(None, "journal_mode", "WAL")?;
        conn.busy_timeout(std::time::Duration::from_secs(5))?;
        let version: i64 = conn.pragma_query_value(None, "user_version", |r| r.get(0))?;
        if version < 1 {
            conn.execute_batch(&format!("BEGIN; {SCHEMA_V1} PRAGMA user_version = 1; COMMIT;"))?;
        }
        if version < 2 {
            conn.execute_batch(&format!("BEGIN; {SCHEMA_V2} PRAGMA user_version = 2; COMMIT;"))?;
        }
        Ok(Self(Mutex::new(conn)))
    }

    fn conn(&self) -> std::sync::MutexGuard<'_, Connection> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }

    // ----------------------------------------------------------------- transcripts

    pub fn insert(&self, t: &NewTranscript, prints: &[(u32, Vec<f32>)], links: &[(u32, i64, f32)]) -> Result<i64> {
        let mut c = self.conn();
        let tx = c.transaction()?;
        let ts = now();
        tx.execute(
            "INSERT INTO transcripts(title, file_path, duration, language, model, segments, names, created_at, updated_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?8)",
            params![t.title, t.file, t.duration, t.language, t.model, serde_json::to_string(t.segments)?, serde_json::to_string(t.names)?, ts],
        )?;
        let id = tx.last_insert_rowid();
        for (speaker, emb) in prints {
            let link = links.iter().find(|l| l.0 == *speaker);
            tx.execute(
                "INSERT INTO transcript_speakers(transcript_id, speaker, embedding, person_id, auto, score) VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                params![id, speaker, to_blob(emb), link.map(|l| l.1), link.is_some(), link.map(|l| l.2)],
            )?;
        }
        index_segments(&tx, id, t.segments)?;
        tx.commit()?;
        Ok(id)
    }

    pub fn list(&self) -> Result<Vec<Summary>> {
        let c = self.conn();
        let mut st = c.prepare(
            "SELECT id, title, file_path, duration, language, segments, created_at, updated_at
             FROM transcripts ORDER BY created_at DESC, id DESC",
        )?;
        let rows = st.query_map([], |r| {
            let segs: String = r.get(5)?;
            Ok(Summary {
                id: r.get(0)?,
                title: r.get(1)?,
                file: r.get(2)?,
                duration: r.get(3)?,
                language: r.get(4)?,
                num_speakers: count_speakers(&segs),
                created_at: r.get(6)?,
                updated_at: r.get(7)?,
            })
        })?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    pub fn get(&self, id: i64) -> Result<Stored> {
        let c = self.conn();
        let mut t = c
            .query_row(
                "SELECT id, title, file_path, duration, language, model, created_at, updated_at, segments, names,
                        summary, summary_model, summary_at
                 FROM transcripts WHERE id = ?1",
                [id],
                |r| {
                    let segs: String = r.get(8)?;
                    let names: String = r.get(9)?;
                    Ok((
                        Stored {
                            id: r.get(0)?,
                            title: r.get(1)?,
                            file: r.get(2)?,
                            duration: r.get(3)?,
                            language: r.get(4)?,
                            model: r.get(5)?,
                            created_at: r.get(6)?,
                            updated_at: r.get(7)?,
                            segments: Vec::new(),
                            names: Names::new(),
                            speakers: Vec::new(),
                            summary: match (r.get::<_, Option<String>>(10)?, r.get::<_, Option<String>>(11)?, r.get::<_, Option<i64>>(12)?) {
                                (Some(text), model, at) => Some(SummaryInfo { text, model: model.unwrap_or_default(), created_at: at.unwrap_or(0) }),
                                _ => None,
                            },
                        },
                        segs,
                        names,
                    ))
                },
            )
            .optional()?
            .ok_or_else(|| anyhow!("transcript {id} not found"))?;
        t.0.segments = serde_json::from_str(&t.1)?;
        t.0.names = serde_json::from_str(&t.2).unwrap_or_default();
        t.0.speakers = speaker_links(&c, id)?;
        Ok(t.0)
    }

    /// Saves edits from the editor. Speakers that no longer appear lose their link rows.
    pub fn save(&self, id: i64, title: &str, segments: &[Segment], names: &Names) -> Result<i64> {
        let mut c = self.conn();
        let tx = c.transaction()?;
        let ts = now();
        let n = tx.execute(
            "UPDATE transcripts SET title = ?2, segments = ?3, names = ?4, updated_at = ?5 WHERE id = ?1",
            params![id, title.trim(), serde_json::to_string(segments)?, serde_json::to_string(names)?, ts],
        )?;
        if n == 0 {
            bail!("transcript {id} not found");
        }
        let present: HashSet<u32> = segments.iter().map(|s| s.speaker).collect();
        let existing: Vec<u32> = {
            let mut st = tx.prepare("SELECT speaker FROM transcript_speakers WHERE transcript_id = ?1")?;
            st.query_map([id], |r| r.get(0))?.collect::<rusqlite::Result<_>>()?
        };
        for sp in existing.into_iter().filter(|s| !present.contains(s)) {
            tx.execute("DELETE FROM transcript_speakers WHERE transcript_id = ?1 AND speaker = ?2", params![id, sp])?;
        }
        tx.execute("DELETE FROM segments_fts WHERE transcript_id = ?1", [id])?;
        index_segments(&tx, id, segments)?;
        tx.commit()?;
        Ok(ts)
    }

    /// Stores (or with `None`, removes) the AI summary.
    pub fn set_summary(&self, id: i64, summary: Option<&SummaryInfo>) -> Result<()> {
        let n = self.conn().execute(
            "UPDATE transcripts SET summary = ?2, summary_model = ?3, summary_at = ?4 WHERE id = ?1",
            params![id, summary.map(|s| &s.text), summary.map(|s| &s.model), summary.map(|s| s.created_at)],
        )?;
        if n == 0 {
            bail!("transcript {id} not found");
        }
        Ok(())
    }

    pub fn set_file(&self, id: i64, path: &str) -> Result<()> {
        self.conn().execute("UPDATE transcripts SET file_path = ?2 WHERE id = ?1", params![id, path])?;
        Ok(())
    }

    pub fn delete(&self, id: i64) -> Result<()> {
        let mut c = self.conn();
        let tx = c.transaction()?;
        tx.execute("DELETE FROM segments_fts WHERE transcript_id = ?1", [id])?;
        tx.execute("DELETE FROM transcripts WHERE id = ?1", [id])?;
        tx.commit()?;
        Ok(())
    }

    pub fn search(&self, q: &str) -> Result<Vec<Hit>> {
        let c = self.conn();
        let mut hits = Vec::new();
        let like = format!("%{}%", q.trim().replace('\\', "\\\\").replace('%', "\\%").replace('_', "\\_"));
        if !q.trim().is_empty() {
            let mut st = c.prepare(
                "SELECT id, title FROM transcripts WHERE title LIKE ?1 ESCAPE '\\' ORDER BY created_at DESC LIMIT 50",
            )?;
            for r in st.query_map([&like], |r| Ok((r.get::<_, i64>(0)?, r.get::<_, String>(1)?)))? {
                let (id, title) = r?;
                hits.push(Hit { transcript_id: id, title: title.clone(), segment: -1, start: 0.0, snippet: title });
            }
        }
        let Some(fq) = fts_query(q) else { return Ok(hits) };
        let mut st = c.prepare(
            "SELECT f.transcript_id, t.title, f.seg, f.start, snippet(segments_fts, 0, char(1), char(2), '…', 14)
             FROM segments_fts f JOIN transcripts t ON t.id = f.transcript_id
             WHERE segments_fts MATCH ?1 ORDER BY rank LIMIT 200",
        )?;
        for r in st.query_map([fq], |r| {
            Ok(Hit {
                transcript_id: r.get(0)?,
                title: r.get(1)?,
                segment: r.get(2)?,
                start: r.get(3)?,
                snippet: r.get(4)?,
            })
        })? {
            hits.push(r?);
        }
        Ok(hits)
    }

    // ----------------------------------------------------------------- speakers & people

    pub fn speaker_print(&self, id: i64, speaker: u32) -> Result<Option<Vec<f32>>> {
        let c = self.conn();
        let b: Option<Option<Vec<u8>>> = c
            .query_row(
                "SELECT embedding FROM transcript_speakers WHERE transcript_id = ?1 AND speaker = ?2",
                params![id, speaker],
                |r| r.get(0),
            )
            .optional()?;
        Ok(b.flatten().map(|b| from_blob(&b)))
    }

    pub fn known_people(&self) -> Result<Vec<Known>> {
        let c = self.conn();
        let mut st = c.prepare("SELECT person_id, embedding FROM voiceprints ORDER BY person_id")?;
        let mut out: Vec<Known> = Vec::new();
        for r in st.query_map([], |r| Ok((r.get::<_, i64>(0)?, r.get::<_, Vec<u8>>(1)?)))? {
            let (pid, b) = r?;
            match out.last_mut() {
                Some(k) if k.person_id == pid => k.prints.push(from_blob(&b)),
                _ => out.push(Known { person_id: pid, prints: vec![from_blob(&b)] }),
            }
        }
        Ok(out)
    }

    pub fn person_names(&self, ids: &[i64]) -> Result<Vec<(i64, String)>> {
        let c = self.conn();
        let mut st = c.prepare("SELECT name FROM people WHERE id = ?1")?;
        ids.iter()
            .map(|&id| Ok((id, st.query_row([id], |r| r.get(0))?)))
            .collect()
    }

    /// Links a transcript speaker to a person (creating them if needed) and stores the voiceprint.
    /// Also writes the name into the transcript. Returns the person id.
    pub fn remember(&self, id: i64, speaker: u32, name: &str, print: &[f32]) -> Result<i64> {
        let name = name.trim();
        if name.is_empty() {
            bail!("name is empty");
        }
        let mut c = self.conn();
        let tx = c.transaction()?;
        let ts = now();
        tx.execute("INSERT INTO people(name, created_at) VALUES (?1, ?2) ON CONFLICT(name) DO NOTHING", params![name, ts])?;
        let pid: i64 = tx.query_row("SELECT id FROM people WHERE name = ?1", [name], |r| r.get(0))?;
        // Renamed from someone else: the print this transcript gave the previous person was
        // actually this voice, so it must not keep matching them.
        let previous: Option<i64> = tx
            .query_row(
                "SELECT person_id FROM transcript_speakers WHERE transcript_id = ?1 AND speaker = ?2",
                params![id, speaker],
                |r| r.get(0),
            )
            .optional()?
            .flatten();
        if let Some(old) = previous.filter(|&old| old != pid) {
            tx.execute("DELETE FROM voiceprints WHERE person_id = ?1 AND transcript_id = ?2", params![old, id])?;
        }
        tx.execute(
            "INSERT INTO voiceprints(person_id, transcript_id, embedding, created_at) VALUES (?1, ?2, ?3, ?4)
             ON CONFLICT(person_id, transcript_id) DO UPDATE SET embedding = excluded.embedding, created_at = excluded.created_at",
            params![pid, id, to_blob(print), ts],
        )?;
        tx.execute(
            "DELETE FROM voiceprints WHERE person_id = ?1 AND id NOT IN
             (SELECT id FROM voiceprints WHERE person_id = ?1 ORDER BY created_at DESC, id DESC LIMIT ?2)",
            params![pid, MAX_PRINTS_PER_PERSON],
        )?;
        tx.execute(
            "INSERT INTO transcript_speakers(transcript_id, speaker, embedding, person_id, auto, score) VALUES (?1, ?2, ?3, ?4, 0, NULL)
             ON CONFLICT(transcript_id, speaker) DO UPDATE SET embedding = excluded.embedding, person_id = excluded.person_id, auto = 0, score = NULL",
            params![id, speaker, to_blob(print), pid],
        )?;
        let canonical: String = tx.query_row("SELECT name FROM people WHERE id = ?1", [pid], |r| r.get(0))?;
        set_name(&tx, id, speaker, Some(&canonical))?;
        tx.commit()?;
        Ok(pid)
    }

    /// "That's not them": removes the link; a voiceprint taken from this transcript for that
    /// person is deleted too, so it can't cause the same mistake again.
    pub fn forget_link(&self, id: i64, speaker: u32) -> Result<()> {
        let mut c = self.conn();
        let tx = c.transaction()?;
        let pid: Option<i64> = tx
            .query_row(
                "SELECT person_id FROM transcript_speakers WHERE transcript_id = ?1 AND speaker = ?2",
                params![id, speaker],
                |r| r.get(0),
            )
            .optional()?
            .flatten();
        if let Some(pid) = pid {
            tx.execute("DELETE FROM voiceprints WHERE person_id = ?1 AND transcript_id = ?2", params![pid, id])?;
        }
        tx.execute(
            "UPDATE transcript_speakers SET person_id = NULL, auto = 0, score = NULL WHERE transcript_id = ?1 AND speaker = ?2",
            params![id, speaker],
        )?;
        set_name(&tx, id, speaker, None)?;
        tx.commit()?;
        Ok(())
    }

    pub fn people(&self) -> Result<Vec<Person>> {
        let c = self.conn();
        let mut st = c.prepare(
            "SELECT p.id, p.name, p.created_at,
                    (SELECT COUNT(*) FROM voiceprints v WHERE v.person_id = p.id),
                    (SELECT COUNT(DISTINCT transcript_id) FROM transcript_speakers s WHERE s.person_id = p.id)
             FROM people p ORDER BY p.name COLLATE NOCASE",
        )?;
        let rows = st.query_map([], |r| {
            Ok(Person { id: r.get(0)?, name: r.get(1)?, created_at: r.get(2)?, voiceprints: r.get(3)?, transcripts: r.get(4)? })
        })?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    /// Renames a person everywhere they appear.
    pub fn rename_person(&self, pid: i64, name: &str) -> Result<()> {
        let name = name.trim();
        if name.is_empty() {
            bail!("name is empty");
        }
        let mut c = self.conn();
        let tx = c.transaction()?;
        let clash: Option<i64> = tx
            .query_row("SELECT id FROM people WHERE name = ?1 AND id != ?2", params![name, pid], |r| r.get(0))
            .optional()?;
        if clash.is_some() {
            bail!("Someone called \"{name}\" already exists.");
        }
        tx.execute("UPDATE people SET name = ?2 WHERE id = ?1", params![pid, name])?;
        let links: Vec<(i64, u32)> = {
            let mut st = tx.prepare("SELECT transcript_id, speaker FROM transcript_speakers WHERE person_id = ?1")?;
            st.query_map([pid], |r| Ok((r.get(0)?, r.get(1)?)))?.collect::<rusqlite::Result<_>>()?
        };
        for (tid, sp) in links {
            set_name(&tx, tid, sp, Some(name))?;
        }
        tx.commit()?;
        Ok(())
    }

    /// Deletes a person and all their voiceprints. Names already shown in transcripts stay.
    pub fn delete_person(&self, pid: i64) -> Result<()> {
        let c = self.conn();
        c.execute("UPDATE transcript_speakers SET auto = 0, score = NULL WHERE person_id = ?1", [pid])?;
        c.execute("DELETE FROM people WHERE id = ?1", [pid])?;
        Ok(())
    }
}

fn count_speakers(segments_json: &str) -> u32 {
    #[derive(serde::Deserialize)]
    struct S {
        speaker: u32,
    }
    serde_json::from_str::<Vec<S>>(segments_json)
        .map(|v| v.iter().map(|s| s.speaker).collect::<HashSet<_>>().len() as u32)
        .unwrap_or(0)
}

fn index_segments(tx: &rusqlite::Transaction, id: i64, segments: &[Segment]) -> Result<()> {
    let mut st = tx.prepare("INSERT INTO segments_fts(text, transcript_id, seg, start) VALUES (?1, ?2, ?3, ?4)")?;
    for (i, s) in segments.iter().enumerate() {
        st.execute(params![s.text, id, i as i64, s.start])?;
    }
    Ok(())
}

fn speaker_links(c: &Connection, id: i64) -> Result<Vec<SpeakerLink>> {
    let mut st = c.prepare(
        "SELECT s.speaker, s.person_id, p.name, s.auto, s.score, s.embedding IS NOT NULL
         FROM transcript_speakers s LEFT JOIN people p ON p.id = s.person_id
         WHERE s.transcript_id = ?1 ORDER BY s.speaker",
    )?;
    let rows = st.query_map([id], |r| {
        Ok(SpeakerLink {
            speaker: r.get(0)?,
            person_id: r.get(1)?,
            person_name: r.get(2)?,
            auto: r.get(3)?,
            score: r.get(4)?,
            has_print: r.get(5)?,
        })
    })?;
    Ok(rows.collect::<rusqlite::Result<_>>()?)
}

/// Updates one speaker's display name inside a transcript's `names` JSON.
fn set_name(tx: &rusqlite::Transaction, id: i64, speaker: u32, name: Option<&str>) -> Result<()> {
    let json: Option<String> =
        tx.query_row("SELECT names FROM transcripts WHERE id = ?1", [id], |r| r.get(0)).optional()?;
    let Some(json) = json else { return Ok(()) };
    let mut names: Names = serde_json::from_str(&json).unwrap_or_default();
    match name {
        Some(n) => names.insert(speaker, n.to_string()),
        None => names.remove(&speaker),
    };
    tx.execute("UPDATE transcripts SET names = ?2 WHERE id = ?1", params![id, serde_json::to_string(&names)?])?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::asr::Word;

    fn seg(speaker: u32, start: f64, text: &str) -> Segment {
        Segment { start, end: start + 1.0, text: text.into(), speaker, words: vec![Word { start, end: start + 1.0, text: format!(" {text}") }] }
    }

    fn sample(db: &Db) -> i64 {
        let segs = vec![
            seg(0, 0.0, "Kumusta kayo, team?"),
            seg(1, 1.0, "Okay lang, salamat."),
            seg(2, 2.0, "मैं design team की तरफ से update देती हूँ"),
        ];
        let t = NewTranscript { title: "Weekly sync", file: "/x/meeting.m4a", duration: 3.0, language: "tagalog", model: "m", segments: &segs, names: &Names::new() };
        db.insert(&t, &[(0, vec![1.0, 0.0]), (1, vec![0.0, 1.0])], &[]).unwrap()
    }

    #[test]
    fn upgrades_v1_library_and_stores_summaries() {
        // a library created by v0.2
        let conn = Connection::open_in_memory().unwrap();
        conn.execute_batch(&format!("{SCHEMA_V1} PRAGMA user_version = 1;")).unwrap();
        conn.execute(
            "INSERT INTO transcripts(title, file_path, duration, language, model, segments, names, created_at, updated_at)
             VALUES ('old', '/x.m4a', 1.0, 'en', 'm', '[]', '{}', 1, 1)",
            [],
        )
        .unwrap();
        let db = Db::init(conn).unwrap();
        let v: i64 = db.conn().pragma_query_value(None, "user_version", |r| r.get(0)).unwrap();
        assert_eq!(v, 2);
        let t = db.get(1).unwrap();
        assert_eq!((t.title.as_str(), t.summary), ("old", None));

        let s = SummaryInfo { text: "## Summary\nAll good.".into(), model: "gemma3:4b".into(), created_at: 5 };
        db.set_summary(1, Some(&s)).unwrap();
        assert_eq!(db.get(1).unwrap().summary, Some(s));
        db.set_summary(1, None).unwrap();
        assert_eq!(db.get(1).unwrap().summary, None);
        assert!(db.set_summary(99, None).is_err());
    }

    #[test]
    fn link_to_missing_person_is_rejected() {
        let db = Db::memory().unwrap();
        let segs = vec![seg(0, 0.0, "hi")];
        let t = NewTranscript { title: "t", file: "f", duration: 1.0, language: "en", model: "m", segments: &segs, names: &Names::new() };
        assert!(db.insert(&t, &[(0, vec![1.0])], &[(0, 999, 0.9)]).is_err(), "foreign keys enforced");
        assert!(db.list().unwrap().is_empty(), "transaction rolled back");
    }

    #[test]
    fn insert_list_get_save_delete() {
        let db = Db::memory().unwrap();
        let id = sample(&db);
        let list = db.list().unwrap();
        assert_eq!((list.len(), list[0].num_speakers, list[0].title.as_str()), (1, 3, "Weekly sync"));

        let t = db.get(id).unwrap();
        assert_eq!(t.segments.len(), 3);
        assert_eq!(t.speakers.len(), 2);
        assert!(t.speakers.iter().all(|s| s.person_id.is_none()));

        // merge speaker 1 into 0 and rename
        let mut segs = t.segments.clone();
        segs[1].speaker = 0;
        let names: Names = [(0, "Juan".to_string())].into();
        db.save(id, " Renamed ", &segs, &names).unwrap();
        let t = db.get(id).unwrap();
        assert_eq!(t.title, "Renamed");
        assert_eq!(t.names.get(&0).map(String::as_str), Some("Juan"));
        assert_eq!(t.speakers.iter().map(|s| s.speaker).collect::<Vec<_>>(), vec![0], "row for vanished speaker 1 removed");

        db.delete(id).unwrap();
        assert!(db.list().unwrap().is_empty());
        assert!(db.search("kumusta").unwrap().is_empty(), "search index cleaned up");
    }

    #[test]
    fn search_finds_tagalog_hindi_and_titles() {
        let db = Db::memory().unwrap();
        let id = sample(&db);
        let h = db.search("salam").unwrap(); // prefix
        assert_eq!(h.len(), 1);
        assert_eq!((h[0].transcript_id, h[0].segment, h[0].start), (id, 1, 1.0));
        assert!(h[0].snippet.contains("\u{1}salamat\u{2}"), "{:?}", h[0].snippet);
        assert_eq!(db.search("तरफ").unwrap().len(), 1, "Devanagari search");
        assert_eq!(db.search("KUMUSTA team").unwrap().len(), 1, "case-insensitive, all words");
        assert_eq!(db.search("weekly").unwrap()[0].segment, -1, "title match");
        assert!(db.search("\" OR * NEAR(").unwrap().is_empty(), "hostile input is harmless");
        assert!(db.search("   ").unwrap().is_empty());
    }

    #[test]
    fn remember_recognise_rename_forget() {
        let db = Db::memory().unwrap();
        let id = sample(&db);
        let pid = db.remember(id, 1, " Maria ", &[0.0, 1.0]).unwrap();
        // same name (any case) -> same person; prints are per transcript
        assert_eq!(db.remember(id, 1, "maria", &[0.0, 1.0]).unwrap(), pid);
        let t = db.get(id).unwrap();
        assert_eq!(t.names.get(&1).map(String::as_str), Some("Maria"));
        let link = t.speakers.iter().find(|s| s.speaker == 1).unwrap();
        assert_eq!((link.person_id, link.auto), (Some(pid), false));

        let people = db.people().unwrap();
        assert_eq!((people.len(), people[0].voiceprints, people[0].transcripts), (1, 1, 1));
        assert_eq!(db.known_people().unwrap()[0].prints, vec![vec![0.0, 1.0]]);

        db.rename_person(pid, "Maria Santos").unwrap();
        assert_eq!(db.get(id).unwrap().names.get(&1).map(String::as_str), Some("Maria Santos"));
        let other = db.remember(id, 0, "Juan", &[1.0, 0.0]).unwrap();
        assert!(db.rename_person(other, "maria santos").is_err(), "name clash");

        // Juan was wrong: renaming speaker 0 to Pedro moves this transcript's print to Pedro
        let pedro = db.remember(id, 0, "Pedro", &[1.0, 0.0]).unwrap();
        let people = db.people().unwrap();
        assert_eq!(people.iter().find(|p| p.id == other).unwrap().voiceprints, 0);
        assert_eq!(people.iter().find(|p| p.id == pedro).unwrap().voiceprints, 1);

        db.forget_link(id, 1).unwrap();
        let t = db.get(id).unwrap();
        assert!(!t.names.contains_key(&1));
        assert!(t.speakers.iter().find(|s| s.speaker == 1).unwrap().person_id.is_none());
        assert_eq!(db.people().unwrap().iter().find(|p| p.id == pid).unwrap().voiceprints, 0);

        db.delete_person(pedro).unwrap();
        assert_eq!(db.people().unwrap().len(), 2);
        assert_eq!(db.get(id).unwrap().names.get(&0).map(String::as_str), Some("Pedro"), "names in transcripts stay");
    }

    #[test]
    fn voiceprints_are_capped_per_person() {
        let db = Db::memory().unwrap();
        let segs = vec![seg(0, 0.0, "hi")];
        let mut pid = 0;
        for i in 0..(MAX_PRINTS_PER_PERSON + 5) {
            let id = db
                .insert(&NewTranscript { title: "t", file: "f", duration: 1.0, language: "en", model: "m", segments: &segs, names: &Names::new() }, &[], &[])
                .unwrap();
            pid = db.remember(id, 0, "Ana", &[i as f32, 1.0]).unwrap();
        }
        let people = db.people().unwrap();
        assert_eq!(people.iter().find(|p| p.id == pid).unwrap().voiceprints, MAX_PRINTS_PER_PERSON);
    }
}
