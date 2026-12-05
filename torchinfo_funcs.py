"""مولّد تلقائياً — مكتبة torchinfo لـ APL.

مكتبة torchinfo للغة APL.

كل الأسماء وُلّدت آلياً من معرّفات الحزمة الحقيقية torchinfo، وتُرجم كل اسم إلى مسار
Python كامل. كل عنصر يشير إلى كائن Python حقيقي في الحزمة.
"""

import re

TORCHINFO_FUNCS = {
    "تورتشينفو_تورتشينفو_أضف_ميسينج_كونتينير_ليرس": "torchinfo.torchinfo.add_missing_container_layers",
    "تورتشينفو_تورتشينفو_ابلي_هوكس": "torchinfo.torchinfo.apply_hooks",
    "تورتشينفو_تورتشينفو_امسح_مخزّن_فوروارد_باس": "torchinfo.torchinfo.clear_cached_forward_pass",
    "تورتشينفو_تورتشينفو_بروسيس_ينبوت": "torchinfo.torchinfo.process_input",
    "تورتشينفو_تورتشينفو_ترافيرس_ينبوت_بيانات": "torchinfo.torchinfo.traverse_input_data",
    "تورتشينفو_تورتشينفو_جلب_إجمالي_ميموري_وسيد": "torchinfo.torchinfo.get_total_memory_used",
    "تورتشينفو_تورتشينفو_جلب_ديفيك": "torchinfo.torchinfo.get_device",
    "تورتشينفو_تورتشينفو_جلب_كوريكت_ينبوت_سيزيس": "torchinfo.torchinfo.get_correct_input_sizes",
    "تورتشينفو_تورتشينفو_جلب_ينبوت_بيانات_سيزيس": "torchinfo.torchinfo.get_input_data_sizes",
    "تورتشينفو_تورتشينفو_جلب_ينبوت_تينسور": "torchinfo.torchinfo.get_input_tensor",
    "تورتشينفو_تورتشينفو_سطّح": "torchinfo.torchinfo.flatten",
    "تورتشينفو_تورتشينفو_سوماري": "torchinfo.torchinfo.summary",
    "تورتشينفو_تورتشينفو_ضبط_تشيلدرين_ليرس": "torchinfo.torchinfo.set_children_layers",
    "تورتشينفو_تورتشينفو_ضبط_ديفيك": "torchinfo.torchinfo.set_device",
    "تورتشينفو_تورتشينفو_فاليدات_وسير_بارامس": "torchinfo.torchinfo.validate_user_params",
    "تورتشينفو_تورتشينفو_فوروارد_باس": "torchinfo.torchinfo.forward_pass",
    "تورتشينفو_تورتشينفو_كونستروكت_بر_هوك": "torchinfo.torchinfo.construct_pre_hook",
    "تورتشينفو_تورتشينفو_كونستروكت_هوك": "torchinfo.torchinfo.construct_hook",
    "تورتشينفو_فورماتينج_فورماتينج_خيارات": "torchinfo.formatting.FormattingOptions",
    "تورتشينفو_فورماتينج_فورماتينج_خيارات_جلب_إجمالي_ويدث": "torchinfo.formatting.FormattingOptions.get_total_width",
    "تورتشينفو_فورماتينج_فورماتينج_خيارات_جلب_بدء_نص": "torchinfo.formatting.FormattingOptions.get_start_str",
    "تورتشينفو_فورماتينج_فورماتينج_خيارات_ضبط_لير_اسم_ويدث": "torchinfo.formatting.FormattingOptions.set_layer_name_width",
    "تورتشينفو_فورماتينج_فورماتينج_خيارات_فورمات_رو": "torchinfo.formatting.FormattingOptions.format_row",
    "تورتشينفو_فورماتينج_فورماتينج_خيارات_لير_معلومات_إلى_رو": "torchinfo.formatting.FormattingOptions.layer_info_to_row",
    "تورتشينفو_فورماتينج_فورماتينج_خيارات_ليرس_إلى_نص": "torchinfo.formatting.FormattingOptions.layers_to_str",
    "تورتشينفو_فورماتينج_فورماتينج_خيارات_نص": "torchinfo.formatting.FormattingOptions.str_",
    "تورتشينفو_فورماتينج_فورماتينج_خيارات_هيدير_رو": "torchinfo.formatting.FormattingOptions.header_row",
    "تورتشينفو_لير_معلومات_برود": "torchinfo.layer_info.prod",
    "تورتشينفو_لير_معلومات_جلب_تشيلدرين_ليرس": "torchinfo.layer_info.get_children_layers",
    "تورتشينفو_لير_معلومات_رجيتاتر": "torchinfo.layer_info.rgetattr",
    "تورتشينفو_لير_معلومات_لير_معلومات": "torchinfo.layer_info.LayerInfo",
    "تورتشينفو_لير_معلومات_لير_معلومات_بارامس_بيرسينت": "torchinfo.layer_info.LayerInfo.params_percent",
    "تورتشينفو_لير_معلومات_لير_معلومات_تشيك_ريكورسيف": "torchinfo.layer_info.LayerInfo.check_recursive",
    "تورتشينفو_لير_معلومات_لير_معلومات_جلب_بارام_عدد": "torchinfo.layer_info.LayerInfo.get_param_count",
    "تورتشينفو_لير_معلومات_لير_معلومات_جلب_كيرنيل_حجم": "torchinfo.layer_info.LayerInfo.get_kernel_size",
    "تورتشينفو_لير_معلومات_لير_معلومات_جلب_لير_اسم": "torchinfo.layer_info.LayerInfo.get_layer_name",
    "تورتشينفو_لير_معلومات_لير_معلومات_كالكولات_حجم": "torchinfo.layer_info.LayerInfo.calculate_size",
    "تورتشينفو_لير_معلومات_لير_معلومات_كالكولات_ماكس": "torchinfo.layer_info.LayerInfo.calculate_macs",
    "تورتشينفو_لير_معلومات_لير_معلومات_كالكولات_نوم_بارامس": "torchinfo.layer_info.LayerInfo.calculate_num_params",
    "تورتشينفو_لير_معلومات_لير_معلومات_ليفتوفير_بارامس": "torchinfo.layer_info.LayerInfo.leftover_params",
    "تورتشينفو_لير_معلومات_لير_معلومات_ليفتوفير_ترينابل_بارامس": "torchinfo.layer_info.LayerInfo.leftover_trainable_params",
    "تورتشينفو_لير_معلومات_لير_معلومات_ماكس_إلى_نص": "torchinfo.layer_info.LayerInfo.macs_to_str",
    "تورتشينفو_لير_معلومات_لير_معلومات_نوم_بارامس_إلى_نص": "torchinfo.layer_info.LayerInfo.num_params_to_str",
    "تورتشينفو_لير_معلومات_نيستيد_قائمة_حجم": "torchinfo.layer_info.nested_list_size",
    "تورتشينفو_موديل_إحصاءات_موديل_إحصاءات": "torchinfo.model_statistics.ModelStatistics",
    "تورتشينفو_موديل_إحصاءات_موديل_إحصاءات_إلى_ريدابل": "torchinfo.model_statistics.ModelStatistics.to_readable",
    "تورتشينفو_موديل_إحصاءات_موديل_إحصاءات_إلى_ميجابيتيس": "torchinfo.model_statistics.ModelStatistics.to_megabytes",
    "تورتشينفو_موديل_إحصاءات_موديل_إحصاءات_عشري_إلى_ميجابيتيس": "torchinfo.model_statistics.ModelStatistics.float_to_megabytes",
    "تورتشينفو_موديل_إحصاءات_موديل_إحصاءات_فورمات_اوتبوت_نوم": "torchinfo.model_statistics.ModelStatistics.format_output_num",
    "تورتشينفو_ينومس_رو_سيتينجس": "torchinfo.enums.RowSettings",
    "تورتشينفو_ينومس_فيربوسيتي": "torchinfo.enums.Verbosity",
    "تورتشينفو_ينومس_كولومن_سيتينجس": "torchinfo.enums.ColumnSettings",
    "تورتشينفو_ينومس_نمط": "torchinfo.enums.Mode",
    "تورتشينفو_ينومس_ونيتس": "torchinfo.enums.Units",
}

TORCHINFO_CONSTS = {
    "تورتشينفو_ينومس_رو_سيتينجس_ASCII_ONLY": "torchinfo.enums.RowSettings.ASCII_ONLY",
    "تورتشينفو_ينومس_رو_سيتينجس_DEPTH": "torchinfo.enums.RowSettings.DEPTH",
    "تورتشينفو_ينومس_رو_سيتينجس_HIDE_ريكورسيف_ليرس": "torchinfo.enums.RowSettings.HIDE_RECURSIVE_LAYERS",
    "تورتشينفو_ينومس_رو_سيتينجس_VAR_NAMES": "torchinfo.enums.RowSettings.VAR_NAMES",
    "تورتشينفو_ينومس_فيربوسيتي_QUIET": "torchinfo.enums.Verbosity.QUIET",
    "تورتشينفو_ينومس_فيربوسيتي_افتراضي": "torchinfo.enums.Verbosity.DEFAULT",
    "تورتشينفو_ينومس_فيربوسيتي_فيربوس": "torchinfo.enums.Verbosity.VERBOSE",
    "تورتشينفو_ينومس_كولومن_سيتينجس_INPUT_SIZE": "torchinfo.enums.ColumnSettings.INPUT_SIZE",
    "تورتشينفو_ينومس_كولومن_سيتينجس_MULT_ADDS": "torchinfo.enums.ColumnSettings.MULT_ADDS",
    "تورتشينفو_ينومس_كولومن_سيتينجس_NUM_بارامس": "torchinfo.enums.ColumnSettings.NUM_PARAMS",
    "تورتشينفو_ينومس_كولومن_سيتينجس_اوتبوت_SIZE": "torchinfo.enums.ColumnSettings.OUTPUT_SIZE",
    "تورتشينفو_ينومس_كولومن_سيتينجس_بارامس_بيرسينت": "torchinfo.enums.ColumnSettings.PARAMS_PERCENT",
    "تورتشينفو_ينومس_كولومن_سيتينجس_ترينابل": "torchinfo.enums.ColumnSettings.TRAINABLE",
    "تورتشينفو_ينومس_كولومن_سيتينجس_كيرنيل_SIZE": "torchinfo.enums.ColumnSettings.KERNEL_SIZE",
    "تورتشينفو_ينومس_نمط_EVAL": "torchinfo.enums.Mode.EVAL",
    "تورتشينفو_ينومس_نمط_TRAIN": "torchinfo.enums.Mode.TRAIN",
    "تورتشينفو_ينومس_ونيتس_AUTO": "torchinfo.enums.Units.AUTO",
    "تورتشينفو_ينومس_ونيتس_NONE": "torchinfo.enums.Units.NONE",
    "تورتشينفو_ينومس_ونيتس_تيرابيتيس": "torchinfo.enums.Units.TERABYTES",
    "تورتشينفو_ينومس_ونيتس_جيجابيتيس": "torchinfo.enums.Units.GIGABYTES",
    "تورتشينفو_ينومس_ونيتس_ميجابيتيس": "torchinfo.enums.Units.MEGABYTES",
}

IMPORT_MODULES = ['torchinfo', 'torchinfo.enums', 'torchinfo.formatting', 'torchinfo.layer_info', 'torchinfo.model_statistics', 'torchinfo.torchinfo']
IMPORT_CHECK = r"(?<![\w.])(?:torchinfo)\."
IMPORT_STATEMENT = "import " + ", ".join(IMPORT_MODULES)

TORCHINFO_HELP = [
    "# torchinfo - مكتبة torchinfo للغة APL",
]

_TORCHINFO_TOKEN = re.compile(
    r"(?P<dot>\.)?"
    r"(?P<word>(?!\d)[\w\u064B-\u065F\u0670]+)"
    r"(?P<open>\s*\()?"
)

USER_NAMES = set()


def _torchinfo_replace(match):
    dot = match.group("dot")
    word = match.group("word")
    open_paren = match.group("open")
    if word in USER_NAMES:
        return match.group(0)
    if dot:
        return match.group(0)
    if word in TORCHINFO_CONSTS:
        return TORCHINFO_CONSTS[word]
    if word in TORCHINFO_FUNCS:
        return TORCHINFO_FUNCS[word] + (open_paren or "")
    return match.group(0)


def TORCHINFO_SUBSTITUTE(text):
    """يترجم كلمات المكتبة في نص واحد ويُرجع المترجم."""
    if not text:
        return text
    return _TORCHINFO_TOKEN.sub(_torchinfo_replace, text)
