# Tests for Biff

Do them whenever it suits you; nothing is blocked on them. Tick them off by editing this file on GitHub (change `[ ]` to `[x]` in the title line) or just tell me in the chat.
Format: `## ID · title`, then `When:`, `Why:`, numbered steps, `Send:` (what to paste into the chat). Newest tests are added at the bottom.

## [ ] T1 · Table turn test (indoors, 5 minutes)
When: any time, no need to go outside.
Why: the compass orientation shows spikes of hundreds of degrees per second. A table test with known turns tells me how noisy it is and how accurate a turn is.
(Replay needs a clip of at least 10 s: with 2.6 s the compass lag search has too few steps to mean anything.)
1. Open the recorder, set Camera to 720p, hold the phone upright (portrait is fine) against a book or mug on a table so the camera looks along the table.
2. Start. Leave it completely still for 10 seconds.
3. Press Mark, turn the phone 90 degrees to the right on the spot (without lifting it), wait 5 seconds. Repeat that 4 times (a full circle), pressing Mark before each turn.
4. Stop and paste the report. Save both files and open them in Replay as well (field of view 70 degrees): the video yaw should come out as about 360 degrees in total (the true turn), and the compass slope should say how far the compass and the video differ.
Send: the whole report (I look at "orientation movement between marks": it should say about 90 degrees per turn and almost nothing while still) and the Replay result text.

## [ ] T2 · Daylight ride walk, with Replay (outdoors, 10 minutes)
When: daylight, dry.
Why: the key question: does the rotation measured from the video agree with the compass? If yes, video can replace the missing gyro.
1. Landscape, Camera 720p, Frame rate automatic. Start, walk slowly for 20 to 30 seconds.
2. While walking, press Mark, pan the phone slowly left, then right, then back to centre (about 3 seconds each way). Press Mark again after.
3. Stop. Save both files (video and sensor log).
4. Open the Replay page, pick both files, leave Field of view at 70 degrees, press Analyse. Note how many seconds it took on the phone.
Send: the Replay result text, the recorder report, and the seconds Replay took.

## [ ] T2b · Straight walk, phone held fixed (outdoors, 5 minutes)
When: daylight, dry. Do this before T2.
Why: the first real Replay (9 Dec, 18.6 s walk) said net yaw -168 deg and net pitch +215 deg with only 23 % of tracked points agreeing. I found and fixed such a leak with a rendered test video (see CLAUDE.md), but real scenes differ: this is the real-world control with no turning at all. Use the build shown bottom-right after the next deploy.
1. Portrait or landscape (say which), Camera 720p. Start, walk straight for 20 seconds, holding the phone steady and pointing straight ahead. Do not pan or tilt on purpose. Stop. Save both files.
2. Replay: pick both files, field of view 70 degrees, Analyse.
Send: the Replay result text. The true turn is about 0 degrees; whatever it says instead is the leak.

## [ ] T3 · Can the camera reach 30 fps (outdoors, 5 minutes)
When: daylight.
Why: the camera gave 14 to 25 fps. With the "30 required" setting I find out whether that is fixable.
1. Landscape, Camera 720p, set Frame rate to "30 required". Start, record 20 seconds, Stop.
2. Same again at Camera 480p with "30 required".
Send: both reports (the "camera:" lines show the delivered size, fps and the camera's own capture timing; the notes show if the phone refused the request).

## [ ] T4 · Handlebar mount (outdoors, only when safe)
When: a quiet, safe path, daylight. Do not touch the phone while riding: press Start before you set off and Stop after you stop.
Why: vibration, heat, battery, real speed on GPS, and a real view of the road.
1. Mount the phone landscape on the handlebar, camera forward. Note the battery percentage.
2. Start, ride slowly for 1 to 2 minutes (walking pace first, then a normal pace), Stop, note the battery percentage and whether the phone felt hot.
3. Save both files, open Replay with them.
Send: the report, the Replay result, battery before and after, and whether the phone got hot or the page stopped.

## [ ] T5 · Long recording (5 minutes, indoors is fine)
When: any time, phone on charge is fine.
Why: video is held in memory until Stop. I need to know if a 5 minute recording survives on your phone.
1. Camera 720p. Start, leave the phone on a table for 5 minutes, Stop.
2. Check that both save links appear and the video plays.
Send: whether it worked, the "video X MB" figure shown just before Stop, and the report.

> **Interface changed on 10 Dec 2026 (build newer than 14ba0e7).** The Perception page is now one full-screen picture. Everything named in T6 to T9 is in the menu (the three-line button, top right): **Model** has Compute (CPU / WebGPU), Depth size, Segmentation size and "Load the depth network now"; **Input** has the file picker and "Depth on this file" / "Segmentation on this file". What is shown is the view selector at the bottom left: it shows only the active view, a tap goes to the next one (Input, Depth, Segmentation, Map), press and hold opens all of them. The page is now `web/` itself (Recorder: `web/recorder.html`, Replay: `web/replay.html`). The camera is the "Camera off" / "Live" label under the speed (tap to turn on and off). Timings appear in the line at the bottom and in full under **Diagnostics** (with Copy buttons) and **About** (statistics).
> "Live: depth / segmentation / both" is now: switch = Depth or Segmentation (runs only that network), or Model > While the camera runs > "Depth and segmentation".

## [ ] T6 · Depth network on your phone (any time, indoors is fine, 5 minutes)
When: any time; Wi-Fi recommended (the network is a 57 MB download).
Why: the depth network is the first learned part of the pipeline. I need to know if it loads and how fast it runs on your phone, on the CPU and on its GPU (WebGPU).
1. Open the Perception page. Note what the first line says about WebGPU ("available" or "not available").
2. With "Backend: CPU": press Load network, wait for "Network loaded", pick any photo or a video from the phone, press Run. Note the four run times.
3. Press the Backend button once (it changes to WebGPU), press Load network again, press Run again. Note the four run times, or the error.
Send: the page text after step 2 and after step 3 (copy it), the phone model is already known.

## [ ] T7 · Segmentation on your phone (any time, indoors is fine, 5 minutes)
When: any time, after the next deploy (the build id bottom-right must be newer than 1a90f5b).
Why: the depth network took about 2 s per picture in my sandbox; segmentation should take about 0.7 s at the Phone size and about 3.6 s at the Standard size. Your phone is the target, so I need its real time and whether the Standard size runs out of memory.
1. Open the Perception page (the Perception link at the top of the Recorder). Press Backend once if you want to try WebGPU (CPU is the default).
2. Pick a picture or video (a street, a room, or a video you recorded). Press "Run segmentation". The first press downloads 14 MB.
3. Note "warm run" (ms), and whether the coloured overlay looks plausible (road purple, sky blue, building grey, vegetation green).
4. Press "Segmentation size" to switch to Standard, press Run segmentation again, note the warm run. Do the same with Backend set to WebGPU if the page says WebGPU is available.
5. Do the same with a portrait picture or video (a portrait recording) and a landscape one.
Send: the text under "Run segmentation" for each of those runs (or just the lines "warm run" and "classes over 0.5 %"), and whether the page ever stopped, reloaded or showed "Failed".

## [ ] T8 · Live camera on your phone (outdoors if you can, 5 minutes)
When: after the next deploy (the build id bottom-right must be newer than 889523a).
Why: the networks now run on the live camera picture. I need the real frame rate on your phone and whether it keeps running without heat or memory trouble.
1. Open the Perception page, press Load network (57 MB, Wi-Fi recommended), wait for "Network loaded".
2. Press "Live: depth" once or twice to choose depth / segmentation / depth and segmentation, then press "Live camera" and allow the camera.
3. Point the phone at a street or a path for about a minute, then press "Stop live".
4. Do the same for "segmentation" only (needs no depth network) and for both.
Send: the text after Stop for each mode (it shows milliseconds per network and frames per second), whether the phone got hot, and whether the page ever reloaded or showed "Failed".

## [ ] T9 · Depth size on your phone (5 minutes)
When: after the next deploy (build id newer than dbed90c).
Why: the Standard depth network (266 px) measures better in my sandbox but costs about 2.6 times as much; I need its real time and memory on your phone.
1. Perception page, Backend CPU. Press "Depth size" once (it says Standard 266), press Load network (another 57 MB), pick a photo, press Run. Note the four run times.
2. Press "Depth size" again (Phone 196), Load network, Run, note the times.
Send: the page text after each Run, and whether the page ran out of memory or reloaded at the 266 size.

## T10: map view on the phone (10 Dec 2026)
Needs: real GPS and the real OpenStreetMap tiles (cannot be tested in the sandbox). Outdoors, open the app, grant location, switch to **Map** (tap the view selector until it says Map).
Check: the map appears centred on your dot within a few seconds; one finger moves it; two fingers zoom (and move) without the page itself zooming; the centre button above the selector brings the dot back to the middle; the centre button is greyed in every other view;
while walking the dot keeps moving and the map follows until you pan it yourself. Report: anything that jumps, lags or shows grey tiles, and the accuracy circle against reality.

## T11: video file as input (10 Dec 2026)
In the menu, Input: choose a video from the phone (for example a Recorder ride), then tap "Video paused" at the top left. Switch to Depth or Segmentation with the view selector: it should play and be processed live, a second tap pauses. Report the frames per second shown under About and whether the picture lags.

## T12: speed on the phone with SIMD and threads (10 Dec 2026)
The page now uses SIMD CPU kernels (sandbox: 3.2x faster than before) and, when the browser allows it, several CPU threads (sandbox: another 1.5x). Open the app once, wait for it to reload by itself (the service worker takes over, first visit only), then menu → About → Device must say more than 1 "compute thread(s)".
Run the camera with Depth, then Segmentation (Model → Segmentation size Phone), and note the ms per frame under About. Then Model → CPU threads → Half, and All, and note the difference. Before this change the phone needed 2.9 s (segmentation Phone) and about 7 s (depth 196, estimated).
If Device says 1 thread: tell me (the service worker or isolation failed on that phone). If the page shows no map tiles in the Map view while the threaded build runs, tell me too (OSM tile headers).

## T13: ego-motion on a real ride (10 Dec 2026, needs T1/T2b first)
Why: the ego-motion estimator (`crates/core/src/ego.rs`) is only checked on rendered clips; with the real depth network it drifts 4-15 deg in 10 s there. I need real footage with a known answer.
Record with the Recorder: (a) phone held still on a table, 20 s (truth: no motion), (b) walk straight 30 m with the phone held fixed, pointing ahead (truth: heading constant, 30 m; count steps or use a tape), (c) ride a straight path with a measured length (for example 50 m between two marks, press Mark at each).
Send the three recordings (video + log). No app change is needed to test.
Status: clip (a) arrived 10 Dec 2026 and is scored in CLAUDE.md (still part passes: 0.13-0.57 deg, 0.07-0.58 m); clip (b) walk arrived (scored in CLAUDE.md: the declared test failed, 35/40 deg over 30 s, mostly at the Mark presses; steady part 1-5 deg yaw), the walked distance was not given; clip (c) ride is still missing.
Third clip (walk indoors, 30 steps) arrived and failed the held-out test (yaw +9, pitch +11.5 deg in 12 s); the pitch depends on the field of view, so T14 is now the most useful test.
For clips (b) and (c): wait 2 s after Record before the first Mark and 2 s after the last Mark before Stop; do NOT touch the phone while walking (press Mark with the phone braced, or have the marks 3 s before and after the walk). Tell me the distance walked.
T14 (field of view): put the phone in portrait on a table, a 1 m ruler or sheet of known width exactly 2 m in front, record 5 s with the Recorder, tell me the width and the distance; I can then compute the real horizontal field of view the estimator needs.

The ride clips of 10 Dec (6 walks, 4 trains) are scored in CLAUDE.md. No more walking or train clips are needed. Still useful: T14 (field of view with a ruler at 2 m) and the table turn with 4 x 90 deg (truth for rotation), because the walks have no exact reference.

T14 answered (10 Dec 2026, A4 sheet on a table, landscape 1280x720): horizontal field of view of the main camera about 68.8 deg along the long side, so about 42-43 deg along the short side (portrait). The estimator already assumed 43. Method and limits are in CLAUDE.md. No ruler needed any more.

T1 answered (10 Dec 2026, four clips, details in CLAUDE.md): 4 x 90 deg pans measured 346 / 299 / 328 deg (limit 335-385), roll and pitch drift 6-26 deg while gravity says the phone stayed level within 2 deg. IMPORTANT for every recording: switch the phone's screen auto-rotate OFF (lock the orientation) before pressing Record. In one clip Android rotated the camera picture three times mid-recording and made it unusable as an exact test.

## T15: new screen controls on the phone (10 Dec 2026, 5 minutes, indoors is fine)
Open the app, then check and tell me what you see:
1. Full screen button (round, left of the menu button): it only exists if Chrome supports full screen. Tap it: do the URL bar and system bars disappear? Does the icon change? Does it come back on the second tap (or the back gesture)?
2. Tap the view selector until you reach Render: a dark perspective grid with an arrowhead (you). Is it readable, does it fill the screen in portrait and landscape?
3. Quiet view: only time and date and four buttons. Press Play with no playlist: Settings should open on Quiet. Paste a YouTube playlist link or id, Save, press Play. Does music start? Do Pause, Next, Previous and Stop work? Does the title show? Does it keep playing when you switch to another view, and when the screen turns off?
4. In Settings, Quiet, switch "Show player" on: a small player box appears (YouTube asks for a visible player of at least 200x200); off again hides it. If music only works with the player shown, tell me.
Not verifiable in my sandbox: YouTube itself is blocked there, so the player was tested against a stand-in that answers like YouTube's documented messages.

## T16: field of view of the Recorder in landscape (10 Dec 2026, 5 minutes, any time)
Why: the landscape table pan (Recorder, 1280x720) reads 312 of 360 deg (-13 %) while both portrait pans read 344-352; I ruled out the tracker (more pyramid levels), the picture edges (lens distortion, using only the centre) and the depth. What is left is that the Recorder's landscape stream may have a wider field of view than the 68.8 deg measured in the normal camera app (the A4 clip came from the camera app, not from the Recorder).
Do: lock screen rotation, open the **Recorder** (not the camera app), phone in LANDSCAPE on a table, the A4 sheet flat on the table in front of the camera (as in the first A4 clip), record 5 s, Stop. Send me the mp4 and the log. Then, if you like, one more 4 x 90 deg pan in landscape with the Recorder, same as the first one.

## T17: indoor depth network on the phone (10 Dec 2026, 3 minutes, indoors)
Settings, Depth scene: Indoors, then Depth view with your hand 30 cm in front of the camera, then the wall. The status line says "nearest ..." for the closest point. Tell me the number for the hand and for a wall you can measure (tape measure, a few metres), for 196 and 266. Expected from the laser tests: about right on average, 30-40 % off per pixel. The first press loads another 57 MB.

## T18: Motion setting, phone lying still (10 Dec 2026, 3 minutes, after the next dev build)
Why: your Motion row (3.4 pictures per second, 991 of 1441 pictures without an answer, yaw +5, pitch +4, roll +6 after about 7 minutes) cannot be judged without knowing the truth. A phone that does not move has a known answer.
Do: Settings, Motion (experimental): On. Phone flat on a table, camera looking at the room (a wall with some texture, not a blank one), screen on. Live, Depth view. Do not touch it for 60 seconds. Open About, copy the "Motion (experimental)" row.
Limits decided before: yaw, pitch and roll each within 1 degree, path under 0.5 depth units; and the row now says how many pictures had no answer because no depth existed yet, and how many pictures per second it manages. Then repeat once with the phone in your hand held as still as you can, and once walking 10 steps with the phone held fixed pointing ahead: send all three rows.

## T19: map scale from the camera height (10 Dec 2026, 10 minutes, outdoors on a paved street or path, after the next dev build)
Why: the depth network puts everything 3-6 times too far, so the Render map is too big. The map now corrects this from the camera height (Settings, Camera height: Bike 1.2 m / Walking 1.4 m / 1.6 m / Off; default 1.4). The correction was tested on laser depth (DIODE) and on a rendered street, not on a real walk or ride.
Do: measure the height of the lens above the ground with a tape (write it down, set the nearest button). Put two markers on the ground (shoes, bottles) exactly 3 m apart across a path or along a kerb, about 5-8 m in front of you. Play a video of it or walk slowly towards them with Live in the Render view for 30 seconds, camera pointing forward and slightly down.
Send me: a screenshot of the Render view with the markers visible and the status line (it shows "scale x... (the network puts the ground ... m below the camera, set ... m)"), and the height you measured.
Limits decided before: the markers' distance on the map within 3 m +-25 % (2.25-3.75 m) with the correction on; with it Off I expect it to fail (map too big). A path of known width (a lane of 3 m, a pavement of 2 m) also works if you cannot place markers.

## T20: map size 100 m on the phone (11 Dec 2026, 5 minutes, any walk or a video of one)
Settings, Map size: 100 m (the map starts again). Play a walking or riding video in the Render view (or walk with Live) for 60 seconds, then drag the view round (one finger sideways) so that you look backwards. Does the street you passed still show behind the arrow? Is the picture still smooth when you drag (the Diagnostics line shows the drawing time and the number of cells)? Send a screenshot of the view looking backwards with the status line.
Limits decided before: drawing under 150 ms per picture on your phone, the passed street visible for at least 30 s after you left it.

## T21: map speed against GPS speed (11 Dec 2026, 5 minutes, outdoors, Live camera, after the next dev build)
Why: the Render debug line now says "speed: map X m/s, GPS Y m/s (xN)". The map speed comes from the tracker and the camera-height scale, GPS speed is independent, so the ratio N tells how metric the map is (1.00 = perfect). It only means something with the live camera outdoors (video files have no GPS).
Do: Settings, Camera height: the value nearest to your lens height. Camera on, Render view, walk at an even pace for 30 s with the phone held steady and pointing forward and a bit down. Open Settings, Diagnostics and copy (or screenshot) the line that starts with "memory".
Limits decided before: N between 0.75 and 1.33 on a walk with a road or path in the picture. I expect it to miss while the tracker's translation is unreliable (see CLAUDE.md, the table and walk clips); the number tells me whether the scale or the tracker is the weak part.

## T22 Video files: play once, at the phone's speed
Pick a walking video (Input, Source, Video file), Render view, Live. Expected now: the clip waits on its first picture while the networks load, then plays slowly (the status line fps stays about 0.2 and the clip moves about half a second per picture), and stops by itself with "The video has ended." The "pictures in the memory" counter should end near twice the clip length in seconds (a 30 s clip: about 60 pictures; before: about 15 and repeats). Report the counter and how long the run took.

## T15b Quiet player after the isolated-page fix
Open the app (a visit after the first one, so it is isolated), Quiet view, Settings, Quiet: a playlist, Play. Expected: the title appears and music plays; after closing and reopening the app it plays again. If not, say what the status line says. Also try with the screen off and with the Quiet settings switch "Show the YouTube player" on.

## T25: depth and segmentation on the real graphics card, with the new network engine (11 Dec 2026, 10 minutes, the laptop that showed "device is poisoned")
The networks no longer go through the deep-learning library on the graphics card: own kernels, each submission waited for. Everything was checked on a software adapter only. Open the app, Settings, Development on, Compute = WebGPU only (no reload any more), Depth size Standard, Segmentation size Standard, press "Test WebGPU" (it multiplies matrices with the page's kernel, the speed is printed), then Live or a picture in the Depth view.
Send me: the "Test WebGPU" text, the depth and segmentation times (Statistics), and any error text. Limits decided before: no "device is poisoned" or "device hung" in 20 pictures in a row, depth Standard under 1 s per picture on a discrete card (the software adapter needs 60 s, so this is a guess), and the depth numbers (nearest / median) within 1 % of what Compute = CPU shows for the same picture.

## T26: both places at once (card and CPU worker), the default mapping and the measured placement (11 Dec 2026, 15 minutes, a computer with a real graphics card; the phone for part C)
New: Compute = Auto (the default) puts every network on the card by default and on a CPU worker (its own threads, off the page's thread) as the second place; a measurement, not a setting, moves a pass. Checked only on the software adapter of the sandbox, where the card is slower than the CPU.
A. Laptop with a card, Settings, Development on, Compute = Auto, Depth size and Segmentation size Standard, Render view, Live. After a minute open Statistics, "Where the networks run": it shows per network the time measured on the GPU and on the CPU, which place the next pass goes to, and how many passes left the default.
 Limits decided before: both times are measured without anyone pressing anything (background test, a few minutes); the Render view (depth and segmentation in the same picture) is faster with Auto than with "WebGPU only" and than with "CPU only" (whole-picture time in the status line, 30 pictures each; "faster" = at least 10 % lower median); the page stays responsive while Live runs (scrolling the menu works); no "device is poisoned" in 20 pictures.
B. Training while Live runs (Training on, Compute = Auto): the line says "card reserved for training: CPU" during bursts and the networks keep answering from the CPU worker; training steps per second at least as high as with Compute = WebGPU only and no Live.
C. The phone (Android 10, no WebGPU there): Compute = Auto must say "CPU worker only (N threads)" in the places line and run exactly like "CPU only"; the page must stay responsive during a depth pass (the old CPU build froze for seconds). Send the statistics text, the depth and segmentation times and the number of threads.
Send me: the "Where the networks run" text before and after, the status-line pictures-per-second for each Compute setting, and any error text. If a place stays "not measured" for more than 10 minutes, send the Latest message text.

## T27 Patch size 25 / 12 / 6 cm (Render view, ground and walls)
Settings, Views, Render: "Patch size". Record or play a walk with houses along the street (Development on, Training on, Render view, ground colours set to Learned by Baseline).
1. For each size (25, 12, 6 cm), play the same clip once and read "Training result" (copy far / constant / gain+offset S, number of patches, test patches): does gain+offset stay better than copy-far with 20 or more test patches at 12 and 6 cm? (The sandbox has no real walk clip: the ground far-to-near pairs came out as 0 patches on the only street video it has, a dolly over a still photo.)
2. Houses segment on Camera colours: do walls show windows, doors, fences at 12 and 6 cm that the 25 cm view merges? Note the drawing time (debug line "drawing N ms", Development on) and whether the phone stays fluid: in the sandbox drawing took 20 ms (25 cm), 118 ms (12 cm), 127 ms (6 cm).

## T28: cleaning network, a night of training on the laptop (12 Dec 2026)
Edge or Chrome on the laptop (needs the File System Access API). Settings, Development on. Open Development, "Cleaning network". 1. Choose save file (once). 2. Input source: Video file, Render view, Live; the clip plays at the speed of the networks and each picture adds one training pair (about 2 pairs per clip second when a picture takes 0.5 s or longer: 1,000 pairs need about 8 to 9 minutes of video; different places and light matter more than the count). When a video ends pick the next one: the pairs stay in the page (the page must stay open). 3. Start training (it waits until 16 training pairs exist). The Training pairs picture and the "Cleaning network" picture update at every save. 4. Next day: reload the app, Load model file, Choose save file (the same file keeps going), Start training. Pairs are not kept between page loads, so the first minutes need a video again.
Send me: the text under "Cleaning network" after about 1,000 pairs and a few thousand steps (it holds the held-out score: raw render, cleaned render, holes, pixels with a patch, and "cleaned against ANOTHER picture's truth"), ms per step, whether the training was on the graphics card, and whether the saved file loads. Limits decided before: cleaned error <= 0.90 x raw error on the held-out blocks, the other-truth number at least 1.10 x the cleaned error, no page error, a file written every N steps. Unknown on a real card: step time (the sandbox CPU needs 0.5 to 0.6 s per step of 8 crops of 64 x 64).

## T29: the Render view's triangles on a real graphics card (12 Dec 2026, 5 minutes, the laptop)
New: the triangles of the Render view are drawn by the card (WebGPU), and with Compute = Auto the page times the card against the CPU rasteriser and uses the faster one. The sandbox has only a software adapter, so the speed is unknown.
Open the app, Settings, Development on, play a video in the Render view (or the camera), turn and zoom with a finger for 10 seconds, then Settings, Development, Statistics, "Where the Render view draws".
Send me: that line ("card x ms / CPU y ms, now on the ..."), and say whether turning and zooming feel smoother than in the build before (they should), and whether the picture looks right (surfaces closed, no black or missing areas, the rider arrow on top). Limit decided before: the card time is below the CPU time on a real card (if not, say which card), no error text.
Also try Compute = CPU only (must draw on the CPU) and WebGPU only.

## T30: removed (13 Dec 2026)
No cleaning network ships with the page any more; train one (or load your own file) in Development, Cleaning network.

## T31 Render view: cars from the newest picture, fewer smears, gap fill (12 Dec 2026)
On the phone, Render view, Settings > Views > Render > "What is drawn": (1) turn "Cars, trucks and buses" off and on while a car is in view: the cars disappear and return; (2) rotate the scene: are there fewer stretched streaks than before, and is the picture too empty to be useful; (3) turn on "Fill gaps with the cleaning network": note the ms in the status line (development mode on) and whether it is usable on the phone; turn it off if it is too slow. Report screenshots.

## T32: network file dialog on the phone (12 Dec 2026)
Open the app with a fresh browser profile (or clear the site data). Expect: a dialog asks for the depth network (name and size), nothing downloads before you press a button. Press "Download and save to file": Chrome on Android has no save picker, so a 49 MB download arrives in Downloads; check that the app goes on and says "Networks loaded". Then clear the site data again, open the app, press "Load from file…" and pick the file from Downloads: it must load without a download. Choose Depth size 518 px with the cache empty and press X: the setting must jump back to 266 px. Report: did the 49 MB download work without the page running out of memory, how long, and does the status bar (top right) show the GPS, camera, compute, networks and training icons readably at arm's length.

## T33: smallest networks first, the speed test and the offer (12 Dec 2026, phone and laptop)
New: a fresh browser starts with the smallest networks (depth 196 px, segmentation 192×384). About 3 s after they are loaded the page times two passes of each in the background and offers a bigger size by a pop-up ONLY when the predicted time of that size is at most 500 ms ("near real time"). The prediction is the measured time × the ratio of the work (depth 6.2 / 12.0 / 58 / 212 GMAC, segmentation 2.05 / 9.9). "Not now" is remembered for that size. In the sandbox (4 CPU cores) the prediction was within 30 % of the measured time (see CLAUDE.md for the numbers); a phone and a card are untested.
1. Phone, fresh profile: the depth dialog asks for the 99 MB weights (Hugging Face), then the segmentation dialog; after "Networks loaded" wait 30 s. Does a pop-up come? Settings, Development on shows "Speed test: one 196 px depth pass takes N ms" and the predictions for the bigger sizes in Latest message. Send me those numbers: on the phone every bigger size should be predicted far above 500 ms (no pop-up), on the laptop with a card the 266 / 518 sizes may qualify.
2. Laptop: if the pop-up comes, press "Use it": the size should load without a new question for 266 and 518 Small (the weights are shared), and with a 390 MB download dialog for "518 px Base" (CC-BY-NC, test only). Is the prediction in the pop-up close to what the Statistics show for that size afterwards?
3. "Not now", reload: the same size must not come again.
Send me: Latest message text, the pop-up text, and the Statistics line "Where the networks run".

## T34: the graphics card lost on the phone (12 Dec 2026)
Biff's phone showed "Background test of a network on the GPU failed: graphics device lost (Unknown): A valid external Instance reference no longer exists. (BufferAsyncError)" after a ride in a subway station with the camera off. The page now shows a lost card on the status bar (the lightning icon turns red, its title says why) and in the status line, and Auto leaves the card out until it is started again (change Compute or a network size, or reload). Please try: (1) Settings, Development, Compute Auto, wait with the camera off for 10 minutes, then lock the screen for a minute and unlock: does the lightning icon turn red? (2) Long-press the icon area or tap it: the title text says the reason. (3) Press a network size button: the icon goes normal again. Send me the Statistics line "Where the networks run" and the icon's text. If the card is lost every time the screen turns off, that is the phone's browser taking the card away, not a bug in the networks.

## T35: start without a connection, and the download bar on the phone (12 Dec 2026)
New: the service worker keeps every file of the app in the browser and uses the kept copy ONLY when the server cannot be reached; the page then says so (status line, and the networks icon turns yellow with "loaded from the copy kept in this browser"). The download dialog shows a bar with MB, %, speed and time left, and a broken connection can be continued ("Continue the download (from … MB)") instead of starting again.
1. Open the app online once and let the networks load (default sizes). Switch on flight mode, close the tab, open the app again (from the address bar or the home screen). Expect: the app starts, "Networks loaded", the networks icon is yellow and its text says it runs from the kept copy. Then switch the connection on again: the status line should say to reload for the newest build; a reload makes the icon green again.
2. Same with the tab left in the background for hours (Chrome discards it): focus it in flight mode.
3. Fresh profile, depth network not yet downloaded: press Download, watch the bar. Switch flight mode on for 10 seconds in the middle, then off: the dialog should say how far it got and offer "Continue the download (from … MB)". Press it: the bar continues, the file passes the sha256 check, "Networks loaded". Send me a screenshot of the dialog with the bar, and the speed it showed.
4. Does Chrome keep the files (the app is about 20 MB of wasm and graph files, the networks are separate)? If the page says "could not be kept for a start without a connection", send me that line (storage full or blocked).

## T36: the compute server on a rented NVIDIA machine (12 Dec 2026, about one hour of rental, needs Biff)
Follow `docs/SERVER.md` (workflow, public package, vast.ai instance, environment variables, open `<link>/health` on the phone). Limits decided before: `/health` says `ok` over https from the phone; the container log says `backend ort:cuda` and `built outdoor-small-266 in N s` (with `FSD_PRELOAD`); `POST /v1/infer` of a real JPEG with the token answers 200 and a wrong token 401; send me the log, the per-picture times (the server's own decode / depth / seg milliseconds are in the answer, the page does not show them yet) and the instance's card name and price per hour. If the container stops, the log line says why (that is the design: no quiet CPU). Nothing here is tested yet: the image, CUDA, the tunnel and the https step are all open.

T36 also covers the page as the client (12 Dec 2026): on the phone choose Development, Compute, Remote server, type the https address of the rented machine and the token, press "Test the server" (it must say the backend and the networks), then the Render view. Limits decided before: the page does not ask for any weights file, a pass of depth 518 returns in under about 1.5 s on the card plus the upload (the statistics line splits the time into "picture to pack", "server network", KB sent and received per pass), a wrong token says 401 with the token hint, a server that is stopped says "did not answer" and nothing falls back to the phone's own networks. Open: mixed content / CORS from the Pages origin to the tunnel (FSD_ORIGIN must be exactly `https://biffjezos.github.io`), the upload time over mobile data (about 0.45 MB per big-size pair), and the wasm packing time on the phone (the sandbox: 4 ms per picture).

T36 update (12 Dec 2026): the first rental is the cheapest card on offer (about $0.03 an hour, 5 GB VRAM, probably a Pascal-class card), so the limits above change: the test networks are depth 196 and segmentation 192x384 (the app's defaults), the time limit is not set (note the server's own milliseconds from the Statistics line), and the question is whether the whole chain works: image pulled, `backend ort:cuda` in the log (or a clear `START FAILED`), the `FSD ADDRESS` line, `/health` over https from the phone, the app's "Test the server", then the Render view. Steps are in `docs/SERVER.md` (On vast.ai).

## T37: training the cleaning network on the compute server, with the phone (12 Dec 2026, needs Biff and a running server)
Start the server with `-e FSD_TRAIN_DIR=/data/train` (docs/SERVER.md; an instance restart loses the folder unless it is on a volume). On the phone: Development, Compute (address and token as for T36), Cleaning network training, "Train on: Compute server". Play a video in the Render view for a few minutes so pairs collect, then Start training (no save file needed). Limits decided before: the line "server: training · step N · P pairs ..." appears and N rises; the page's own "step" follows it within about 4 s (the weights come back by themselves) and the Render view with "Fill gaps with the cleaning network" on uses the new weights without any button; Stop ends it and the server's status says "not training"; a stopped or unreachable server shows "Trying again" and the phone does not train by itself. Open and not measured: the server's steps per second on the rented card's 5 CPU cores (the sandbox: 0.44 s per step on 4 shared cores), the upload over mobile data (about 30-100 KB per pair), whether the phone's Chrome keeps polling with the screen off.

## T38: Large depth network and the server's network list, on a real machine (17 Dec 2026, needs Biff and a rented card)
Limits decided before: on the rented server press "Server networks" in Development, then "Fetch" on `outdoor-large`: the row goes `downloading` (MB counter rises) then `ready` (1341 MB) within the card machine's connection time; the page, with Compute = Remote and depth size 518 Large, says "Networks loaded" and the depth pass returns (note the server's ms in the Statistics line; the 4-core sandbox needs about 60 s native single thread, ONNX Runtime on a card is expected well under a second, NOT measured). The browser must download nothing during this (check the network panel: no `.safetensors`). Open: the real Hugging Face download by the server (only tested from a local `file://` source), `curl` in the image, Large on a 5 GB card (1.3 GB weights, the 518 px activations at fp32 are not measured), a phone sending a 100 MB ONNX file over mobile data ("Send ONNX file": a 30 minute limit, then an error).
