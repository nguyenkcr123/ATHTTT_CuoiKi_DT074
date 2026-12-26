class Demo {
 void doPost(Request request, Response response) throws Exception {
  String x=request.getParameter("x");
  xpath.evaluate("//user[@id="+x+"]", document);
 }
}
