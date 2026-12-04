"""Results Azure Speech really sent for Mercer Island clips (F0, en-US, detailed, westus3, phrase list
"Hey Juniper"/"Juniper"), captured 2026-12-04 by one call per clip, copied verbatim, message by message.

The 28 calls fell into the 6 shapes in ``INVENTORY``; ``LIVE`` holds one or two representative clips of
each (none with private speech), so the protocol rules are checked against every shape the service sent.
"""

# Every one of the 28 calls, by shape. A shape is the message sequence, plus the first speech.phrase's status,
# its NBest length and which of each entry's fields had words (D, L, I, M: Display, Lexical, ITN, MaskedITN;
# "-" for none). Every NBest entry had all four fields and a Confidence; MaskedITN was always "". The second
# speech.phrase was always EndOfDictation (Id, RecognitionStatus, Offset, Duration, Channel).
SILENT = ("turn.start", "speech.phrase", "speech.enddetected", "speech.phrase", "turn.end")
SPOKEN = ("turn.start", "speech.startdetected", "speech.hypothesis", "speech.phrase", "speech.enddetected",
          "speech.phrase", "turn.end")
INVENTORY = {  # shape -> (clips, messages, status, best entry's fields with words, each other guess's)
    1: ("4d38fd87 f382dc8f 777b3dd2 815fc5d0 0c692336 54973ca5 0ccbc78e 18e54a41 d7b0911e b83d30d1 e164f3e9 "
        "e22ebda5", SILENT, "InitialSilenceTimeout", "-", []),
    2: ("84d01a5b 115d83c4 aac0ae3d 7bba7d7a 297cc5ea 18de45fd", SPOKEN, "Success", "DLI", ["DLI"]),
    3: ("bf2bded2 9087b304 fbd71586 822c07e8 16773450", SILENT, "InitialSilenceTimeout", "-", ["DLI"] * 4),
    4: ("4558d3c0 be183d4d fcb58ad1", SILENT, "InitialSilenceTimeout", "-", ["DLI"]),
    5: ("c5dec8ce", SILENT, "InitialSilenceTimeout", "-", ["DLI"] * 2),
    6: ("a0cf7bf6", SPOKEN[:3] + SPOKEN[2:], "Success", "DLI", ["DLI"] * 4),  # two hypotheses
}
# clip -> (its shape, [(path, body), ...] as received)
LIVE = {
    '20261201T020032-f382dc8f': (1, [
        ('turn.start', '{\n  "context": {\n    "serviceTag": "dca65034309540a5b744ebce051d23a3"\n  }\n}'),
        ('speech.phrase', '{"Id":"b50035faee6b4ea080a80b197618920b","RecognitionStatus":"InitialSilenceTimeout","Offset":0,"Duration":30000000,"Channel":0,"DisplayText":"","NBest":[{"Confidence":0.0,"Lexical":"","ITN":"","MaskedITN":"","Display":""}]}'),
        ('speech.enddetected', '{"Offset":30000000}'),
        ('speech.phrase', '{"Id":"7b9296d0ea6648ec901ff29ba31a87dd","RecognitionStatus":"EndOfDictation","Offset":30000000,"Duration":0,"Channel":0}'),
        ('turn.end', '{}'),
    ]),
    '20261201T022121-c5dec8ce': (5, [
        ('turn.start', '{\n  "context": {\n    "serviceTag": "85b80e187cdb4e6c98e22b937653d2ef"\n  }\n}'),
        ('speech.phrase', '{"Id":"7a30d251069e4e998248174d4364b0d2","RecognitionStatus":"InitialSilenceTimeout","Offset":0,"Duration":29600000,"Channel":0,"DisplayText":"","NBest":[{"Confidence":0.0,"Lexical":"","ITN":"","MaskedITN":"","Display":""},{"Confidence":0.09538146,"Lexical":"hey cortana","ITN":"hey cortana","MaskedITN":"","Display":"hey cortana"},{"Confidence":0.043514717,"Lexical":"hey","ITN":"hey","MaskedITN":"","Display":"hey"}]}'),
        ('speech.enddetected', '{"Offset":30000000}'),
        ('speech.phrase', '{"Id":"ac800770775a4522a1062ab8f60f3b2d","RecognitionStatus":"EndOfDictation","Offset":30000000,"Duration":0,"Channel":0}'),
        ('turn.end', '{}'),
    ]),
    '20261201T030250-a0cf7bf6': (6, [
        ('turn.start', '{\n  "context": {\n    "serviceTag": "7c5f930578044ab2962523c41f1be577"\n  }\n}'),
        ('speech.startdetected', '{"Offset":5100000}'),
        ('speech.hypothesis', '{"Id":"9b800099dcd443cfb2a65a33b2656512","Text":"30","Offset":5100000,"Duration":2100000,"PrimaryLanguage":{"Language":"en-US"},"Channel":0}'),
        ('speech.hypothesis', '{"Id":"8f4e730bcf374aa5a5db4ab94c283758","Text":"30 outside","Offset":1900000,"Duration":8900000,"PrimaryLanguage":{"Language":"en-US"},"Channel":0}'),
        ('speech.phrase', '{"Id":"8bb656596bc042f9afcd5f433fc89824","RecognitionStatus":"Success","Offset":1900000,"Duration":9600000,"Channel":0,"DisplayText":"30 outside.","NBest":[{"Confidence":0.07912228,"Lexical":"thirty outside","ITN":"30 outside","MaskedITN":"","Display":"30 outside."},{"Confidence":0.07407394,"Lexical":"thirty nine","ITN":"thirty nine","MaskedITN":"","Display":"thirty nine"},{"Confidence":0.08096954,"Lexical":"thirty eight outside","ITN":"thirty eight outside","MaskedITN":"","Display":"thirty eight outside"},{"Confidence":0.06562099,"Lexical":"thirty one time","ITN":"thirty one time","MaskedITN":"","Display":"thirty one time"},{"Confidence":0.07979735,"Lexical":"thirty on time","ITN":"thirty on time","MaskedITN":"","Display":"thirty on time"}]}'),
        ('speech.enddetected', '{"Offset":30000000}'),
        ('speech.phrase', '{"Id":"a946b42dc75447b2a297d64f4aa0dc7e","RecognitionStatus":"EndOfDictation","Offset":30000000,"Duration":0,"Channel":0}'),
        ('turn.end', '{}'),
    ]),
    '20261201T032028-aac0ae3d': (2, [
        ('turn.start', '{\n  "context": {\n    "serviceTag": "77baadd415d640f5ad4e54f2b1f77da5"\n  }\n}'),
        ('speech.startdetected', '{"Offset":12800000}'),
        ('speech.hypothesis', '{"Id":"08640c4a7aed452aafa476ea626013d4","Text":"Hey Juniper","Offset":12800000,"Duration":7600000,"PrimaryLanguage":{"Language":"en-US"},"Channel":0}'),
        ('speech.phrase', '{"Id":"8bd65a349a4d4870bf4bd22ec200f9c2","RecognitionStatus":"Success","Offset":12800000,"Duration":10800000,"Channel":0,"DisplayText":"Hey, Juniper.","NBest":[{"Confidence":0.71444356,"Lexical":"Hey Juniper","ITN":"Hey Juniper","MaskedITN":"","Display":"Hey, Juniper."},{"Confidence":0.4911155,"Lexical":"hey juniper hey","ITN":"hey juniper hey","MaskedITN":"","Display":"Hey Juniper hey"}]}'),
        ('speech.enddetected', '{"Offset":30000000}'),
        ('speech.phrase', '{"Id":"db4cfa0b61fe4e588ddb61837ecd4b01","RecognitionStatus":"EndOfDictation","Offset":30000000,"Duration":0,"Channel":0}'),
        ('turn.end', '{}'),
    ]),
    '20261202T033409-bf2bded2': (3, [
        ('turn.start', '{\n  "context": {\n    "serviceTag": "36ce8a73379143f4a451bd4dd73b35ff"\n  }\n}'),
        ('speech.phrase', '{"Id":"39aa22a2b73a4b2eafdf226cab7f675f","RecognitionStatus":"InitialSilenceTimeout","Offset":0,"Duration":29600000,"Channel":0,"DisplayText":"","NBest":[{"Confidence":0.0,"Lexical":"","ITN":"","MaskedITN":"","Display":""},{"Confidence":0.04148208,"Lexical":"ok","ITN":"ok","MaskedITN":"","Display":"OK"},{"Confidence":0.041543256,"Lexical":"the","ITN":"the","MaskedITN":"","Display":"the"},{"Confidence":0.041537955,"Lexical":"m","ITN":"m","MaskedITN":"","Display":"m"},{"Confidence":0.041807868,"Lexical":"hey","ITN":"hey","MaskedITN":"","Display":"hey"}]}'),
        ('speech.enddetected', '{"Offset":30000000}'),
        ('speech.phrase', '{"Id":"b8ed7e869b594635876f4b07e63879ee","RecognitionStatus":"EndOfDictation","Offset":30000000,"Duration":0,"Channel":0}'),
        ('turn.end', '{}'),
    ]),
    '20261204T021700-18de45fd': (2, [
        ('turn.start', '{\n  "context": {\n    "serviceTag": "8a4ab3ef34d54d14970e9cb84e0b3d40"\n  }\n}'),
        ('speech.startdetected', '{"Offset":12900000}'),
        ('speech.hypothesis', '{"Id":"04e94539a37b4638b56aa045246ab041","Text":"hey jupiter","Offset":12900000,"Duration":4300000,"PrimaryLanguage":{"Language":"en-US"},"Channel":0}'),
        ('speech.phrase', '{"Id":"5b8a6c314d4b4a688f020a3581d062a3","RecognitionStatus":"Success","Offset":12900000,"Duration":8800000,"Channel":0,"DisplayText":"Hey, Jupiter.","NBest":[{"Confidence":0.8518784,"Lexical":"hey jupiter","ITN":"hey jupiter","MaskedITN":"","Display":"Hey, Jupiter."},{"Confidence":0.58223784,"Lexical":"hey jupiter and","ITN":"hey jupiter and","MaskedITN":"","Display":"hey jupiter and"}]}'),
        ('speech.enddetected', '{"Offset":30000000}'),
        ('speech.phrase', '{"Id":"cda3827af7a24f69a4629ffc46cf585f","RecognitionStatus":"EndOfDictation","Offset":30000000,"Duration":0,"Channel":0}'),
        ('turn.end', '{}'),
    ]),
    '20261204T222848-fcb58ad1': (4, [
        ('turn.start', '{\n  "context": {\n    "serviceTag": "b53e5ac159a84075b9d47b07ddee2b06"\n  }\n}'),
        ('speech.phrase', '{"Id":"2a6be1ebf2a6468a91a948ce9c343355","RecognitionStatus":"InitialSilenceTimeout","Offset":0,"Duration":29600000,"Channel":0,"DisplayText":"","NBest":[{"Confidence":0.0,"Lexical":"","ITN":"","MaskedITN":"","Display":""},{"Confidence":0.040767323,"Lexical":"yeah","ITN":"yeah","MaskedITN":"","Display":"yeah"}]}'),
        ('speech.enddetected', '{"Offset":30000000}'),
        ('speech.phrase', '{"Id":"284f0dc20e4a45259d3ff9b6e09df3fa","RecognitionStatus":"EndOfDictation","Offset":30000000,"Duration":0,"Channel":0}'),
        ('turn.end', '{}'),
    ]),
}
