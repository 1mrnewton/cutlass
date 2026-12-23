title: Multi-camera edit
description: Sync cameras and sound recorders of the same moment and cut between their angles.
tools: draft.query, sync.start, sync.poll, draft.apply, player.look, draft.undo
keywords: multicam, multi-cam, multicamera, angle, line up clips, synchronize, interview, podcast, concert, switch cameras, second camera

Line the clips up with sync.start and sync.poll, make them one multi-camera clip, look at every angle, then write the whole cut list with one draft.apply. Times are microseconds, and every draft.apply sends the revision you read last.

1. Find the clips. draft.query "project", then "track <id>", gives each as id@start+length. They must be on the timeline, on any tracks and in any order: import and place them first if they are not. Take only what recorded the same moment, cameras and sound recorders, not music or titles.
2. Line them up. sync.start {"clips":["a","b","music-1"]}, then sync.poll "<job>" until it is not pending. It changes nothing. Do not edit in between: that makes the job stale and it must be started again. Read each clip= line: sure=yes was placed by sound or timecode; sure=guess was placed by the time its file was made, or not at all, so check it in step 4 and tell the user. drift_ppm over 50 on a long clip means its sound slips slowly out of step: say so.
3. Make the clip. Pass angles= from sync.poll as it is, and sound= as the sound. You may give the angles better names first (Wide, Host, Guest); keep their ids and starts.
   {"op":"create_multicam","segment_id":"cam-1","material_id":"cam-1-draft","angles":[{"id":"angle-1","name":"Wide","clips":[{"segment_id":"a","start":0}],"sync":"sound"},{"id":"angle-2","name":"Close up","clips":[{"segment_id":"b","start":1000000}],"sync":"sound","confidence":0.94},{"id":"angle-3","name":"Recorder","clips":[{"segment_id":"music-1","start":500000}],"sync":"sound","confidence":0.97}],"sound":"angle-3"}
   Then draft.query "segment cam-1": a line an angle says when it plays on the timeline (plays=start+length). Outside that an angle shows nothing, so never cut to it there.
4. Look at every angle. Show one with set_angle, then player.look at two or three times where it plays; do this for each angle with a picture, so you know who or what each one shows. For a guess, find something both cameras saw, such as a clap, and move the angle with slide_angle until it is at the same time.
   {"op":"set_angle","segment_id":"cam-1","angle":"angle-2"}
5. Decide the cuts. Open on the widest angle, show whoever speaks (speech.start over the clip's time gives the words and their times, heard from the sound kept in step 3), and cut at the end of a sentence or on a movement. Hold a shot for two seconds or more unless the user wants it fast, and do not cut to an angle that is blurred, blocked or not playing yet.
6. Write the whole list in one request, so one undo takes it all back. The first cut, at the clip's own start, sets the first angle. replace true starts over from any cut of the clip, so to change the edit send the whole new list again.
   {"op":"cut_angles","segment_id":"cam-1","cuts":[{"at":0,"angle":"angle-1"},{"at":2000000,"angle":"angle-2"},{"at":4000000,"angle":"angle-1"}],"replace":true}
7. Check it. draft.query "track <id>" lists the cuts as id@start+length[angle=id]. player.look a little before and a little after each cut. Move one cut with roll_cut, take one out with join_cuts, and change what one shows with set_angle.
8. Choose the sound. One angle is heard under every cut: a recorder if there is one, else the clearest camera. follow true hears the angle each cut shows instead, which jumps in tone from one camera to the next, so use it only when asked. A camera marked volume=0 was muted; choosing it turns it back up.
   {"op":"set_multicam_sound","segment_id":"cam-1","angle":"angle-3","follow":false}
9. Leave it as a multi-camera clip, so the user can still switch angles. Only when they ask for plain clips, flatten it; it looks and sounds the same.
   {"op":"flatten_multicam","segment_id":"cam-1","sound_track_id":"kept-sound","prefix":"flat"}

To line clips up on their own tracks without a multi-camera clip, send moves= from sync.poll as the requests of one draft.apply instead of step 3. When it says trimmed=, a recorder began before the timeline does and moves= cuts that much off its beginning.

What is refused, with nothing changed: fewer than two clips or more than 64; photos, template clips, and clips played in reverse or at another speed (set them back first); clips whose files are missing; an angle that is only sound as the picture; cuts out of order, outside the clip or inside a transition; flattening a clip with a speed curve or in reverse. Read the reason, fix that and send the request again. sync.start also refuses a clip that is a multi-camera clip already; flatten it first to sync its cameras again.

draft.query "ops create_multicam cut_angles join_cuts set_multicam_sound slide_angle roll_cut flatten_multicam" shows the exact JSON.
