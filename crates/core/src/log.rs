//! The ride log: one JSON object per line (JSON Lines), written by the recorder next to the video file.
//!
//! Time. Every `t` is milliseconds on the page's `performance.now()` clock, so all sensors and the video frames share
//! one clock. `tr` is the same clock read when our handler ran (`t` is the time the browser stamped the event with);
//! the gap between the two is the delivery latency and is useful when estimating the camera-IMU offset later.
//! GPS fixes carry their own epoch time; it is converted with `Meta::time_origin_ms` (`performance.timeOrigin`).
//!
//! Units follow the web APIs: rotation rates in degrees/s, accelerations in m/s², angles in degrees, speed in m/s.
//! A value the device could not provide is `null`.

use serde::{Deserialize, Serialize};

pub const LOG_VERSION: u32 = 1;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "k", rename_all = "snake_case")]
pub enum Record {
    Meta(Meta),
    /// `devicemotion`: gyroscope (`rot`: alpha = about z, beta = about x, gamma = about y) and accelerometer.
    Imu {
        t: f64,
        tr: f64,
        /// Time between samples as the browser reports it (milliseconds in the spec; check the unit when analysing).
        interval: Option<f64>,
        rot: Option<[Option<f64>; 3]>,
        /// Acceleration without gravity, x/y/z.
        acc: Option<[Option<f64>; 3]>,
        /// Acceleration including gravity, x/y/z.
        acg: Option<[Option<f64>; 3]>,
    },
    /// `deviceorientation(absolute)`: the browser's own fused orientation (alpha about z, beta about x, gamma about y).
    Ori {
        t: f64,
        tr: f64,
        absolute: bool,
        /// Which listener delivered it (`deviceorientationabsolute` or `deviceorientation`); older logs lack it.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        src: Option<String>,
        a: Option<f64>,
        b: Option<f64>,
        g: Option<f64>,
    },
    Gps(Gps),
    /// One video frame as seen by `requestVideoFrameCallback`.
    Frame(Frame),
    /// The screen was rotated (the sensor axes are relative to the screen on some devices).
    Screen {
        t: f64,
        angle: f64,
    },
    /// A user marker ("pan", "stop", ...).
    Mark {
        t: f64,
        label: String,
    },
    /// Something went wrong or worth knowing (permission refused, sensor missing, recorder error).
    Note {
        t: f64,
        text: String,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Meta {
    pub v: u32,
    pub ua: String,
    /// `performance.timeOrigin` (ms since the Unix epoch).
    pub time_origin_ms: f64,
    /// `performance.now()` when recording started; the video's time 0 is within a few frames of this.
    pub start_t: f64,
    pub screen_w: f64,
    pub screen_h: f64,
    pub screen_angle: f64,
    pub video_mime: String,
    pub video_w: Option<f64>,
    pub video_h: Option<f64>,
    pub video_fps: Option<f64>,
    /// The track's reported facing mode, zoom and focus mode when the browser tells us.
    pub camera: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Gps {
    /// The fix time converted to the performance clock: `epoch_ms - time_origin_ms`.
    pub t: f64,
    pub tr: f64,
    pub epoch_ms: f64,
    pub lat: f64,
    pub lon: f64,
    pub acc: Option<f64>,
    pub alt: Option<f64>,
    pub alt_acc: Option<f64>,
    pub spd: Option<f64>,
    pub hdg: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Frame {
    /// Callback time (`performance.now()` when our code ran).
    pub t: f64,
    /// `metadata.presentedFrames`: counts the frames shown so far; a jump means frames were skipped.
    pub n: u32,
    /// `metadata.mediaTime` of the frame in the live stream (seconds).
    pub mt: f64,
    /// `metadata.captureTime` when the browser knows it (camera frames): when the sensor captured the image.
    pub ct: Option<f64>,
    /// `metadata.receiveTime`: when the browser received the frame from the camera pipeline.
    pub rt: Option<f64>,
    /// `metadata.presentationTime`.
    pub pt: f64,
    pub w: Option<f64>,
    pub h: Option<f64>,
}

impl Record {
    pub fn to_line(&self) -> String {
        serde_json::to_string(self).expect("a record always serialises")
    }
    pub fn from_line(line: &str) -> Result<Record, serde_json::Error> {
        serde_json::from_str(line)
    }
    /// The time of the record on the performance clock (None for the header).
    pub fn t(&self) -> Option<f64> {
        match self {
            Record::Meta(_) => None,
            Record::Imu { t, .. }
            | Record::Ori { t, .. }
            | Record::Screen { t, .. }
            | Record::Mark { t, .. }
            | Record::Note { t, .. } => Some(*t),
            Record::Gps(g) => Some(g.t),
            Record::Frame(f) => Some(f.t),
        }
    }
}

/// Parse a whole log. Lines that do not parse are returned as errors with their line number instead of being skipped
/// silently (a truncated last line after a crash is expected and is reported, not fatal).
pub fn parse(text: &str) -> (Vec<Record>, Vec<(usize, String)>) {
    let (mut ok, mut bad) = (Vec::new(), Vec::new());
    for (i, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        match Record::from_line(line) {
            Ok(r) => ok.push(r),
            Err(e) => bad.push((i + 1, e.to_string())),
        }
    }
    (ok, bad)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Vec<Record> {
        vec![
            Record::Meta(Meta {
                v: LOG_VERSION,
                ua: "test".into(),
                time_origin_ms: 1.7e12,
                start_t: 1000.5,
                screen_w: 412.0,
                screen_h: 915.0,
                screen_angle: 0.0,
                video_mime: "video/webm".into(),
                video_w: Some(1280.0),
                video_h: Some(720.0),
                video_fps: Some(30.0),
                camera: None,
            }),
            Record::Imu {
                t: 1001.0,
                tr: 1001.4,
                interval: Some(16.0),
                rot: Some([Some(1.0), Some(-2.0), None]),
                acc: None,
                acg: Some([Some(0.1), Some(9.7), Some(0.3)]),
            },
            Record::Ori {
                t: 1002.0,
                tr: 1002.1,
                absolute: true,
                src: None,
                a: Some(90.0),
                b: Some(1.0),
                g: Some(-3.0),
            },
            Record::Gps(Gps {
                t: 1100.0,
                tr: 1100.2,
                epoch_ms: 1.7e12 + 1100.0,
                lat: 48.1,
                lon: 11.5,
                acc: Some(4.0),
                alt: None,
                alt_acc: None,
                spd: Some(5.2),
                hdg: None,
            }),
            Record::Frame(Frame {
                t: 1033.3,
                n: 2,
                mt: 0.033,
                ct: Some(1020.0),
                rt: Some(1025.0),
                pt: 1040.0,
                w: Some(1280.0),
                h: Some(720.0),
            }),
            Record::Screen {
                t: 1200.0,
                angle: 90.0,
            },
            Record::Mark {
                t: 1300.0,
                label: "pan left".into(),
            },
            Record::Note {
                t: 1400.0,
                text: "gps refused".into(),
            },
        ]
    }

    #[test]
    fn every_record_survives_a_round_trip() {
        let text: String = sample().iter().map(|r| r.to_line() + "\n").collect();
        let (ok, bad) = parse(&text);
        assert!(bad.is_empty(), "{bad:?}");
        assert_eq!(ok, sample());
    }

    #[test]
    fn nulls_are_written_as_null_and_the_kind_tag_is_stable() {
        let l = sample()[1].to_line();
        assert!(l.starts_with(r#"{"k":"imu""#), "{l}");
        assert!(l.contains(r#""acc":null"#), "{l}");
        assert!(l.contains(r#""rot":[1.0,-2.0,null]"#), "{l}");
    }

    #[test]
    fn a_truncated_last_line_is_reported_not_fatal() {
        let mut text: String = sample().iter().map(|r| r.to_line() + "\n").collect();
        text.push_str("{\"k\":\"imu\",\"t\":12");
        let (ok, bad) = parse(&text);
        assert_eq!(ok.len(), sample().len());
        assert_eq!(bad.len(), 1);
        assert_eq!(bad[0].0, sample().len() + 1);
    }

    #[test]
    fn time_of_every_record_but_the_header() {
        let s = sample();
        assert_eq!(s[0].t(), None);
        assert!(s[1..].iter().all(|r| r.t().is_some()));
        assert_eq!(s[3].t(), Some(1100.0));
    }
}
