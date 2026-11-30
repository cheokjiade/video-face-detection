# Benchmark media credits

Every file here is public domain or CC0, from Wikimedia Commons (licence checked with the Commons API). Each was scaled to 1280 px wide and re-encoded as JPEG quality 80.

| File | Source | Licence | Author |
|---|---|---|---|
| `tokyo-00.jpg` … `tokyo-24.jpg` | [OpenAI Sora in Action- Tokyo Walk.webm](https://commons.wikimedia.org/wiki/File:OpenAI_Sora_in_Action-_Tokyo_Walk.webm): every 5th frame from frame 300 (0.2 s apart, 5 s in all) | Public domain (AI-generated) | Sora / OpenAI |
| `armstrong.jpg` | [Neil Armstrong pose.jpg](https://commons.wikimedia.org/wiki/File:Neil_Armstrong_pose.jpg) | Public domain | NASA |
| `crew.jpg` | [Apollo 11 Crew.jpg](https://commons.wikimedia.org/wiki/File:Apollo_11_Crew.jpg) | Public domain | NASA |
| `vips.jpg` | [Spiro Agnew and Lyndon Johnson Watch the Apollo 11 Liftoff - GPN-2002-000068.jpg](https://commons.wikimedia.org/wiki/File:Spiro_Agnew_and_Lyndon_Johnson_Watch_the_Apollo_11_Liftoff_-_GPN-2002-000068.jpg) | Public domain | NASA |
| `artemis.jpg` | [Artemis II launch from A Max Brewer Bridge (AFRC2026-0071-03).jpg](https://commons.wikimedia.org/wiki/File:Artemis_II_launch_from_A_Max_Brewer_Bridge_(AFRC2026-0071-03).jpg) | Public domain | NASA |
| `fudan.jpg` | [Ambassador Burns and students from Fudan University and Harvard pose for group photo in Shanghai.jpg](https://commons.wikimedia.org/wiki/File:Ambassador_Burns_and_students_from_Fudan_University_and_Harvard_pose_for_group_photo_in_Shanghai.jpg) | Public domain | U.S. Department of State |
| `yenching.jpg` | [Group photo of Ambassador Burns with students from the Yenching Academy of Peking University.jpg](https://commons.wikimedia.org/wiki/File:Group_photo_of_Ambassador_Burns_with_students_from_the_Yenching_Academy_of_Peking_University.jpg) (upscaled from 1024 px) | Public domain | U.S. Department of State |
| `platform.jpg` | [Evening rush on the Line 4-Yellow platform at Pinheiros station, São Paulo.jpg](https://commons.wikimedia.org/wiki/File:Evening_rush_on_the_Line_4-Yellow_platform_at_Pinheiros_station,_S%C3%A3o_Paulo.jpg) | CC0 | see Commons page |
| `quebec.jpg` | [Pedestrians crossing rue Dalhousie, Quebec City 01.jpg](https://commons.wikimedia.org/wiki/File:Pedestrians_crossing_rue_Dalhousie,_Quebec_City_01.jpg) | CC0 | Wilfredor |
| `crosswalk.jpg` | [People crossing the crosswalk in a city center (Unsplash).jpg](https://commons.wikimedia.org/wiki/File:People_crossing_the_crosswalk_in_a_city_center_(Unsplash).jpg) | CC0 | Saketh Garuda |
| `chinatown.jpg` | [Chinatown street market (Unsplash).jpg](https://commons.wikimedia.org/wiki/File:Chinatown_street_market_(Unsplash).jpg) | CC0 | Lily Lvnatikk |
| `shanghai.jpg` | [Shanghai, China (Unsplash lohK4mWig70).jpg](https://commons.wikimedia.org/wiki/File:Shanghai,_China_(Unsplash_lohK4mWig70).jpg) | CC0 | Pablo Garcia Saldaña |
| `intersection.jpg` | [Crowded Asian intersection (Unsplash).jpg](https://commons.wikimedia.org/wiki/File:Crowded_Asian_intersection_(Unsplash).jpg) | CC0 | Alex Wong |
| `cafeteria.jpg` | [Shopping mall cafeteria (Unsplash).jpg](https://commons.wikimedia.org/wiki/File:Shopping_mall_cafeteria_(Unsplash).jpg) | CC0 | Gerry Roarty |
| `kowloon.jpg` | [Rainy day in a Kowloon alley (Unsplash).jpg](https://commons.wikimedia.org/wiki/File:Rainy_day_in_a_Kowloon_alley_(Unsplash).jpg) | CC0 | Redd Angelo |

`faces/faces.jpg` (with `faces/faces.js`) is derived from the files above, so it carries the same licences: 23 square crops, each a different person's face, cut from `armstrong`, `crew`, `vips`, `platform`, `chinatown`, `shanghai` and `tokyo-00` (the source of each crop is listed in `faces.js`). Faces were found with YuNet; each crop is 1.6x the face box, scaled to 224 px, with an oval fade to grey that hides neighbouring faces. The face-count sweep in `bench.html` places them on a plain background.
