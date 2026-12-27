# en: 6da34e5b
licenses-app =
    { $count ->
        [zero] يخضع Cutlass لترخيص { $license }. وهو مبني دون حزم Rust.
        [one] يخضع Cutlass لترخيص { $license }. وهو مبني باستخدام حزمة Rust واحدة.
        [two] يخضع Cutlass لترخيص { $license }. وهو مبني باستخدام حزمتي Rust.
        [few] يخضع Cutlass لترخيص { $license }. وهو مبني باستخدام { $count } حزم Rust.
        [many] يخضع Cutlass لترخيص { $license }. وهو مبني باستخدام { $count } حزمة Rust.
       *[other] يخضع Cutlass لترخيص { $license }. وهو مبني باستخدام { $count } حزمة Rust.
    }

# en: b46b125e
licenses-by = { $name } من { $author }، بترخيص { $license }.

# en: b6b7931b
licenses-under = { $name } من { $author }، بموجب ترخيص { $license }.

# en: c1172af5
licenses-of = ترخيص { $name }

# en: 803fc5cd
licenses-words = قوائم كلمات للتايلاندية واللاوية والخميرية والبورمية

# en: e75141a0
licenses-person = نموذج العثور على الأشخاص لتأثيرات الجسم

# en: dc4afabb
licenses-tracking = نموذج العثور على الإطار المحدد للتتبّع

# en: cdd4d798
licenses-voice = نموذج الصوت لأدوات تقليل الضوضاء وتحسين الكلام وعزل الكلام

# en: d3afba78
licenses-fonts = الخطوط

# en: 9a8e33e3
licenses-families =
    { $count ->
        [zero] لا تأتي مع التطبيق أي عائلات خطوط للعناوين من جهات أخرى.
        [one] تأتي مع التطبيق عائلة خطوط واحدة للعناوين من جهة أخرى، بترخيص مفتوح.
        [two] تأتي مع التطبيق عائلتا خطوط للعناوين من جهات أخرى، لكل منهما ترخيص مفتوح.
        [few] تأتي مع التطبيق { $count } عائلات خطوط للعناوين من جهات أخرى، لكل منها ترخيص مفتوح.
        [many] تأتي مع التطبيق { $count } عائلة خطوط للعناوين من جهات أخرى، لكل منها ترخيص مفتوح.
       *[other] تأتي مع التطبيق { $count } عائلة خطوط للعناوين من جهات أخرى، لكل منها ترخيص مفتوح.
    }

# en: 2cb7faba
licenses-families-show = إظهار عائلات خطوط العناوين

# en: 18ed05e5
licenses-families-hide = إخفاء عائلات خطوط العناوين
