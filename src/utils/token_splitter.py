#===============================================
# TOKEN SPLITTER CLASS
#===============================================


class SpaCyTokenSplitter:
    def __init__(self, lang: str = "en"):
        self.nlp = self._prepare_pipeline(lang)

    def __call__(self, text):
        doc = self.nlp(text)
        for token in doc:
            yield token.text, token.idx, token.idx + len(token.text)

    def _prepare_pipeline(self, lang: str):
        """Prepare the spacy pipeline.

        Args:
            lang: The spaCy language code, such as "en", or "xx" for a language
                spaCy has no rules for.

        Returns:
            The blank spaCy pipeline of the language with a sentencizer.

        """
        try:
            import spacy
        except ModuleNotFoundError as error:
            raise error.__class__("Please install spacy with: `pip install spacy`")

        nlp = spacy.blank(lang)
        nlp.add_pipe("sentencizer")
        return nlp
