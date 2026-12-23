package com.scytheralpha.cutlass_android

import java.io.File
import javax.xml.parsers.DocumentBuilderFactory
import org.junit.Assert.assertEquals
import org.junit.Test
import org.w3c.dom.Element

/**
 * What the two backup rule files let Android take, read as Android reads
 * them: with no include everything goes, with one only what is named, and
 * an exclude always wins.
 */
class BackupRulesTest {
    private val files = listOf(
        "Cutlass/settings.json",
        "Cutlass/Presets/text.json",
        "Cutlass/Projects/Trip/project.json",
        "Cutlass/Projects/Trip/Resources/beach.mp4",
        "Cutlass/Templates/Trip/Resources/beach.mp4",
        "Cutlass/Stickers/cat.png",
        "Cutlass/Models/speech.bin",
        "Cutlass/Proxies/beach.mp4",
        "Cutlass/Content/index.json",
        "Cutlass/Downloads/clip.mp4",
        "Cutlass/Cache/Thumbnails/1/0.jpg",
        "Cutlass/Cache/GPU/vision-gpu",
        "Cutlass/Logs/cutlass.log",
        "Cutlass/SomethingNew/file",
    )

    private fun rules(file: String, section: String): Element {
        val xml = DocumentBuilderFactory.newInstance().newDocumentBuilder().parse(File("src/main/res/xml/$file"))
        return xml.getElementsByTagName(section).item(0) as Element
    }

    private fun taken(rules: Element, newPhone: Boolean): List<String> {
        fun named(tag: String): List<Element> {
            val found = rules.getElementsByTagName(tag)
            return (0 until found.length).map { found.item(it) as Element }
        }
        fun Element.holds(path: String) = getAttribute("domain") == "file" &&
            (path == getAttribute("path") || path.startsWith(getAttribute("path").trimEnd('/') + "/"))
        val includes = named("include")
        val met = includes.filter { newPhone || it.getAttribute("requireFlags").isEmpty() }
        return files.filter { path ->
            (includes.isEmpty() || met.any { it.holds(path) }) && named("exclude").none { it.holds(path) }
        }
    }

    @Test
    fun the_cloud_gets_settings_and_presets_and_none_of_the_footage() {
        val kept = listOf("Cutlass/settings.json", "Cutlass/Presets/text.json")
        assertEquals(kept, taken(rules("data_extraction_rules.xml", "cloud-backup"), newPhone = false))
        assertEquals(kept, taken(rules("backup_rules.xml", "full-backup-content"), newPhone = false))
    }

    @Test
    fun a_new_phone_gets_everything_but_the_cache_and_the_logs() {
        val moved = files.filterNot { it.startsWith("Cutlass/Cache/") || it.startsWith("Cutlass/Logs/") }
        assertEquals(moved, taken(rules("data_extraction_rules.xml", "device-transfer"), newPhone = true))
        assertEquals(moved, taken(rules("backup_rules.xml", "full-backup-content"), newPhone = true))
    }
}
