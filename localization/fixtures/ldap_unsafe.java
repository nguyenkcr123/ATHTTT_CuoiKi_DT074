class Demo {
 void doPost(Request request, Response response) throws Exception {
  String x=request.getParameter("x");
  ctx.search("base", "(uid="+x+")", controls);
 }
}
