# Windows microphone observations

The Phase 1.1 Windows trial log remains in the original workspace at `outputs/phase11/microphone_trials.csv`. All eight entries were preserved, including the failed and unscored attempts. The transfer carries this aggregate record and a blank template for the next session.

| Observed condition | Windows outcome |
| --- | --- |
| Quiet genuine speech in English | One match |
| Quiet genuine speech in Vietnamese | Two matches |
| Quiet attempt by another speaker | One mismatch |
| Silent input | One invalid-audio result |
| Genuine speech farther from the microphone | One false rejection |
| Genuine speech with heavy background noise | One false rejection |
| Replayed recording | One mismatch in a single logged attempt |

Enrollment was demonstrated on Windows. Heavy rain and headset noise cancellation are possible explanations for the failures. Their effects were not isolated or measured, so the specific cause remains unverified. Increased distance and background noise describe the recorded trial conditions. The one rejected replay provides no evidence of general replay protection. The verifier has no speech liveness mechanism.

For follow-up testing, keep the same frozen threshold and repeat fresh recordings while varying distance, background noise and headset noise cancellation one factor at a time. Record all outcomes, including invalid audio. The small Windows demo is qualitative and does not establish an operating FAR or FRR for physical microphones.
