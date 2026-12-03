# mp4-to-nes
a python code relies on ffmpeg which makes any mp4 into 2min video playback on nes with 1khz pcm audio playback

this particular python code focuses only on create video with red, black and white colours only !!
this software is vibecoded slop and tbh i made it for one solo purpose: porting demo video playback to nes ! 

how to use: python3 mp4_to_nes.py <targetmp4>.mp4 rom_name_you_want.nes

type above bash on same folder as where the .py exists. make sure mp4 is on same place.


update2: this make_32mbhd_onebus.py is more cleaner more detailed version of mp4 to nes conversion. since it does high quality using unified onebus mapper (prg chr rom together at 32mb max), playback quality is decent but low fps and this uses dpcm instead of pcm. so that the audio can be cleaner 33khz, might sound bad due to the nature of audio cut into high quality dpcm slices and stitched together (the switching between dpcm samples!!) well this introduce the static noise on audio.. but note that this is the only current possible way to efficiently use the hardware limitations to run the playback; only working on fceux emulator. mesen didn't implemented onebus and 128mb coolboy mapper. android emulator support is questionable unless the emulator explicitly support onebus, this won't work. the previous unreleased version has poor video quality which used coolboy mapper for 32mb support. the current progress is focused on utilising 128mb coolgirl architecture which uses 128mb prg rom, 512kb chr ram(not rom but ram!!) where i focus on trying to extend v-blank period because the playback is focused on 16:9 aspect ratio, which means top and bottom of frame would remain empty so utilising this time to load pallete on chr ram for seamless playback. wish me good luck..

-------------------------------------------------------------------------------------------------------------------------------update3:
make_coolgirl_169_blank.py uses automatic allocation based on mp4 video length. and for bash use above bash style.
details about this: dynamic allocation, overflow error(for mp4 that go past 128mb), 10fps, 128x96p resolution, better colour system
