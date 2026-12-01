<?xml version="1.0" encoding="UTF-8"?>
<xsl:stylesheet version="1.0" xmlns:xsl="http://www.w3.org/1999/XSL/Transform">
  <xsl:output method="xml" encoding="UTF-8"/>
  <xsl:template match="/">
    <items>
      <xsl:for-each select="//*[local-name()='section' and not(.//*[local-name()='section']) and not(ancestor::*[local-name()='quoted-block' or local-name()='quoted-inline'])]">
        <item>
          <path>
            <xsl:for-each select="ancestor-or-self::*[local-name()='title' or local-name()='subtitle' or local-name()='chapter' or local-name()='division' or local-name()='part' or local-name()='subpart' or local-name()='section']">
              <xsl:if test="./*[local-name()='enum']">
                <step><xsl:value-of select="local-name()"/><xsl:text>|</xsl:text><xsl:value-of select="./*[local-name()='enum']"/></step>
              </xsl:if>
            </xsl:for-each>
          </path>
          <enum><xsl:value-of select="./*[local-name()='enum']"/></enum>
          <heading><xsl:value-of select="./*[local-name()='header']"/></heading>
          <body>
            <xsl:for-each select="./*[local-name()!='enum' and local-name()!='header']">
              <fragment><xsl:value-of select="."/></fragment>
            </xsl:for-each>
          </body>
        </item>
      </xsl:for-each>
    </items>
  </xsl:template>
</xsl:stylesheet>
